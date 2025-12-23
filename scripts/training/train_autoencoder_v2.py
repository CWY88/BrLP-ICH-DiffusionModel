#-----------------------------------------------------------------------
# v1上添加ddp
#-----------------------------------------------------------------------
import os
import argparse
import warnings
import torch
import pandas as pd
from tqdm import tqdm
from monai import transforms
from monai.utils import set_determinism
from monai.transforms import SaveImage

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from torch.nn import L1Loss
from torch.utils.data import DataLoader
from generative.losses import PerceptualLoss, PatchAdversarialLoss
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler

from brlp import const, utils
from brlp import (
    KLDivergenceLoss, GradientAccumulation,
    init_autoencoder, init_patch_discriminator,
    get_dataset_from_pd
)


def setup_ddp():
    """Initializes the distributed process group."""
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def cleanup_ddp():
    """Cleans up the distributed process group."""
    dist.destroy_process_group()


def all_reduce_tensor(tensor):
    """Reduces a tensor across all processes and averages it."""
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', required=True, type=str)
    parser.add_argument('--cache_dir', default=None, type=str)
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--aekl_ckpt', default=None, type=str)
    parser.add_argument('--disc_ckpt', default=None, type=str)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--n_epochs', default=5, type=int)
    parser.add_argument('--max_batch_size', default=2, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--aug_p', default=0.8, type=float)
    args = parser.parse_args()

    # --- DDP Setup ---
    setup_ddp()
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{rank}")
    set_determinism(0)
    # -----------------

    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys={'image_path'}, names=['image']),
        transforms.LoadImageD(image_only=False, keys=['image'], reader="NibabelReader"),
        transforms.EnsureChannelFirstD(keys=['image']),
        transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
        transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
        transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
    ])

    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[dataset_df.split == 'train']
    trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)

    # --- DDP Sampler for Training ---
    train_sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(dataset=trainset,
                              sampler=train_sampler,
                              num_workers=args.num_workers,
                              batch_size=args.max_batch_size,
                              pin_memory=True)
    # --------------------------------

    val_df = dataset_df[dataset_df.split == 'valid']
    valset = get_dataset_from_pd(val_df, transforms_fn, args.cache_dir)

    # --- DDP Sampler for Validation ---
    val_sampler = DistributedSampler(valset, num_replicas=world_size, rank=rank, shuffle=False)
    val_loader = DataLoader(dataset=valset,
                            sampler=val_sampler,
                            num_workers=args.num_workers,
                            batch_size=args.max_batch_size*2,
                            pin_memory=True)
    # ---------------------------------

    num_samples_to_save = 32
    train_sample_ids = list(range(min(num_samples_to_save, len(trainset))))
    val_sample_ids = list(range(min(num_samples_to_save, len(valset))))

    # --- DDP Model Wrapping ---
    autoencoder = init_autoencoder(args.aekl_ckpt).to(device)
    discriminator = init_patch_discriminator(args.disc_ckpt).to(device)

    if rank == 0:
        print("Converting models to SyncBatchNorm for DDP training.")
    autoencoder = torch.nn.SyncBatchNorm.convert_sync_batchnorm(autoencoder)
    discriminator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(discriminator)

    # --- MODIFIED: Added find_unused_parameters=True to solve deadlock ---
    autoencoder = DistributedDataParallel(autoencoder, device_ids=[rank])
    discriminator = DistributedDataParallel(discriminator, device_ids=[rank])
    # ----------------------------------------------------------------------

    adv_weight = 0.025
    perceptual_weight = 0.001
    kl_weight = 1e-7

    l1_loss_fn = L1Loss()
    kl_loss_fn = KLDivergenceLoss()
    adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perc_loss_fn = PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True, fake_3d_ratio=0.2).to(
            device)

    optimizer_g = torch.optim.Adam(autoencoder.parameters(), lr=args.lr)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)

    gradacc_g = GradientAccumulation(actual_batch_size=args.max_batch_size, expect_batch_size=args.batch_size,
                                     loader_len=len(train_loader), optimizer=optimizer_g, grad_scaler=GradScaler())
    gradacc_d = GradientAccumulation(actual_batch_size=args.max_batch_size, expect_batch_size=args.batch_size,
                                     loader_len=len(train_loader), optimizer=optimizer_d, grad_scaler=GradScaler())

    train_avgloss = utils.AverageLoss()
    val_avgloss = utils.AverageLoss()
    writer = SummaryWriter() if rank == 0 else None
    total_counter = 0

    best_val_gen = float('inf')
    best_val_disc = float('inf')

    for epoch in range(args.n_epochs):
        train_sampler.set_epoch(epoch)

        autoencoder.train()
        discriminator.train()

        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), disable=(rank != 0))
        progress_bar.set_description(f'Epoch {epoch}')

        for step, batch in progress_bar:
            images = batch["image"].to(device)
            with autocast(device_type='cuda', enabled=True):
                reconstruction, z_mu, z_sigma = autoencoder(images)
                logits_fake = discriminator(reconstruction.contiguous().float())[-1]
                rec_loss = l1_loss_fn(reconstruction.float(), images.float())
                kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)
                per_loss = perceptual_weight * perc_loss_fn(reconstruction.float(), images.float())
                gen_loss = adv_weight * adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)
                loss_g = rec_loss + kld_loss + per_loss + gen_loss
            gradacc_g.step(loss_g, step)

            with autocast(device_type='cuda', enabled=True):
                logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = discriminator(images.contiguous().detach())[-1]
                d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
                loss_d = adv_weight * discriminator_loss
            gradacc_d.step(loss_d, step)

            # --- MODIFIED: Synchronize all tensors across all GPUs first ---
            rec_loss_reduced = all_reduce_tensor(rec_loss)
            per_loss_reduced = all_reduce_tensor(per_loss)
            gen_loss_reduced = all_reduce_tensor(gen_loss)
            kld_loss_reduced = all_reduce_tensor(kld_loss)
            loss_d_reduced = all_reduce_tensor(loss_d)
            # -------------------------------------------------------------

            # --- DDP: Log Metrics ONLY on rank 0, using the synchronized tensors ---
            if rank == 0:
                train_avgloss.put('Train/Generator/reconstruction_loss', rec_loss_reduced.item())
                train_avgloss.put('Train/Generator/perceptual_loss', per_loss_reduced.item())
                train_avgloss.put('Train/Generator/adversarial_loss', gen_loss_reduced.item())
                train_avgloss.put('Train/Generator/kl_regularization', kld_loss_reduced.item())
                train_avgloss.put('Train/Discriminator/adversarial_loss', loss_d_reduced.item())

                if total_counter % 10 == 0:
                    log_step = total_counter // 10
                    train_avgloss.to_tensorboard(writer, log_step)
                    utils.tb_display_reconstruction(writer, log_step, images[0].detach().cpu(),
                                                    reconstruction[0].detach().cpu())
            # -----------------------------------------------------------------
            total_counter += 1

        # --- DDP: Validation Loop ---
        autoencoder.eval()
        val_progress_bar = tqdm(val_loader, total=len(val_loader), desc=f'Validation Epoch {epoch}', disable=(rank != 0))

        val_gen_sum = 0.0
        val_disc_sum = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_progress_bar:
                with autocast(device_type='cuda', enabled=True):
                    images = batch["image"].to(device)
                    reconstruction, z_mu, z_sigma = autoencoder(images)
                    logits_fake = discriminator(reconstruction.contiguous().float())[-1]
                    rec_loss = l1_loss_fn(reconstruction.float(), images.float())
                    kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)
                    per_loss = perceptual_weight * perc_loss_fn(reconstruction.float(), images.float())
                    gen_loss = adv_weight * adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)

                    logits_real = discriminator(images.contiguous().detach())[-1]
                    d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                    d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                    discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
                    val_loss_d = adv_weight * discriminator_loss

                    # --- MODIFIED: Synchronize all tensors across all GPUs first ---
                    val_rec_loss_reduced = all_reduce_tensor(rec_loss)
                    val_per_loss_reduced = all_reduce_tensor(per_loss)
                    val_gen_loss_reduced = all_reduce_tensor(gen_loss)
                    val_kld_loss_reduced = all_reduce_tensor(kld_loss)
                    val_loss_d_reduced = all_reduce_tensor(val_loss_d)
                    # -------------------------------------------------------------

                    if rank == 0:
                        val_avgloss.put('Val/Generator/reconstruction_loss', val_rec_loss_reduced.item())
                        val_avgloss.put('Val/Generator/perceptual_loss', val_per_loss_reduced.item())
                        val_avgloss.put('Val/Generator/adversarial_loss', val_gen_loss_reduced.item())
                        val_avgloss.put('Val/Generator/kl_regularization', val_kld_loss_reduced.item())
                        val_avgloss.put('Val/Discriminator/adversarial_loss', val_loss_d_reduced.item())

                        # Accumulate separate totals for best-model tracking
                        val_gen_total = (val_rec_loss_reduced + val_kld_loss_reduced +
                                         val_per_loss_reduced + val_gen_loss_reduced)
                        val_disc_total = val_loss_d_reduced
                        val_gen_sum += val_gen_total.item()
                        val_disc_sum += val_disc_total.item()
                        val_batches += 1

        if rank == 0:
            val_avgloss.to_tensorboard(writer, epoch)

        dist.barrier()  # Ensure all processes are synchronized before saving

        # --- DDP: Save checkpoints and images only on rank 0 ---
        if rank == 0:
            torch.save(discriminator.module.state_dict(),
                       os.path.join(args.output_dir, f'discriminator-ep-{epoch}.pth'))
            torch.save(autoencoder.module.state_dict(), os.path.join(args.output_dir, f'autoencoder-ep-{epoch}.pth'))

            # --- Save best checkpoints based on separate G / D val losses ---
            if val_batches > 0:
                val_gen_mean = val_gen_sum / val_batches
                val_disc_mean = val_disc_sum / val_batches
                updated = False

                if val_gen_mean < best_val_gen:
                    best_val_gen = val_gen_mean
                    torch.save(autoencoder.module.state_dict(),
                               os.path.join(args.output_dir, 'best_autoencoder.pth'))
                    updated = True

                if val_disc_mean < best_val_disc:
                    best_val_disc = val_disc_mean
                    torch.save(discriminator.module.state_dict(),
                               os.path.join(args.output_dir, 'best_discriminator.pth'))
                    updated = True

                if updated:
                    with open(os.path.join(args.output_dir, 'best_metric.txt'), 'w') as f:
                        f.write(f'best_val_gen_loss: {best_val_gen:.6f}\n')
                        f.write(f'best_val_disc_loss: {best_val_disc:.6f}\n')
                        f.write(f'epoch: {epoch}\n')
                    print(f'[INFO] New bests — gen: {best_val_gen:.6f}, disc: {best_val_disc:.6f} at epoch {epoch}. Saved best checkpoints.')

        # All ranks participate in saving images.
        autoencoder.eval()
        with torch.no_grad():
            for split, ids, dataset in [('train', train_sample_ids, trainset), ('valid', val_sample_ids, valset)]:
                # Each rank creates the directory. `exist_ok=True` prevents errors.
                epoch_split_dir = os.path.join(args.output_dir, f"epoch_{epoch}", split)
                os.makedirs(epoch_split_dir, exist_ok=True)

                save_image_orig = SaveImage(
                    output_dir=epoch_split_dir,
                    output_ext=".nii.gz",
                    output_postfix="orig",
                    separate_folder=False,  # We will handle folders manually
                    print_log=(rank==0)
                )

                save_image_recon = SaveImage(
                    output_dir=epoch_split_dir,
                    output_ext=".nii.gz",
                    output_postfix="recon",
                    separate_folder=False,  # We will handle folders manually
                    print_log=(rank==0)
                )

                # Each rank gets its unique slice of the IDs to process
                for sample_idx in ids[rank::world_size]:
                    sample = dataset[sample_idx]
                    image = sample["image"].unsqueeze(0).to(device)
                    reconstruction, _, _ = autoencoder(image)

                    basename = os.path.basename(sample['image_meta_dict']['filename_or_obj'])
                    name_without_ext = basename.split('.')[0]

                    # Save original image
                    meta_dict_orig = sample['image_meta_dict'].copy()
                    meta_dict_orig['filename_or_obj'] = os.path.join(epoch_split_dir, f"{name_without_ext}_orig.nii.gz")
                    save_image_orig(image[0].detach().cpu(), meta_data=meta_dict_orig)

                    # Save reconstructed image
                    meta_dict_recon = sample['image_meta_dict'].copy()
                    meta_dict_recon['filename_or_obj'] = os.path.join(epoch_split_dir, f"{name_without_ext}_recon.nii.gz")
                    save_image_recon(reconstruction[0].detach().cpu(), meta_data=meta_dict_recon)

        # All processes wait here until everyone is done saving images before starting the next epoch.
        dist.barrier()
        # -----------------------------------------------------------------

    cleanup_ddp()