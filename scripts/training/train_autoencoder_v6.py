#-----------------------------------------------------------------------
# v5上添加loss自适应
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
from torch.optim.lr_scheduler import LambdaLR

from brlp import const, utils
from brlp import (
    KLDivergenceLoss, GradientAccumulation,
    init_autoencoder, init_patch_discriminator,
    get_dataset_from_pd
)

# --- Added: Added self-adaptive loss weighting class ---
from brlp.losses import UncertaintyLossWrapper
# ----------------------------------------------------------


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
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_weight', default=1.0, type=float)
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--save_freq', default=1, type=int, help="Frequency (in epochs) to save checkpoints and images.")
    # --- MODIFIED: Added arguments for samples to save and checkpointing ---
    parser.add_argument('--num_samples_to_save', default=2, type=int, help="Number of sample images to save from train/val sets.")
    parser.add_argument('--use_checkpointing', action='store_true', help="Enable activation checkpointing to save VRAM.")
    # --- MODIFIED: Added argument for enabling data augmentation ---
    parser.add_argument('--use_augmentation', action='store_true', help="Enable data augmentation during training.")
    # --- MODIFIED: Added argument for enabling adaptive loss weighting ---
    parser.add_argument('--use_adaptive_loss', action='store_true', help="Enable self-adaptive loss weighting based on uncertainty.")
    # --------------------------------------------------------------

    args = parser.parse_args()

    # --- DDP Setup ---
    setup_ddp()
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{rank}")
    set_determinism(0)
    # -----------------

    # --- Modified: chagne name of transforms_fn to base_transforms ---
    # indicate transformed data without augmentation
    base_transforms = transforms.Compose([
        transforms.CopyItemsD(keys={'image_path'}, names=['image']),
        transforms.LoadImageD(image_only=False, keys=['image'], reader="NibabelReader"),
        transforms.EnsureChannelFirstD(keys=['image']),
        transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
        transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
        transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
    ])

    # --- Data Augmentation for Training ---
    train_transforms = transforms.Compose([
        # Same Basic Preprocessing
        transforms.CopyItemsD(keys={'image_path'}, names=['image']),
        transforms.LoadImageD(image_only=False, keys=['image'], reader="NibabelReader"),
        transforms.EnsureChannelFirstD(keys=['image']),
        transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
        transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
        transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image']),
        # Augmentations
        # 1. Random Flipping
        transforms.RandFlipD(keys=['image'], prob=0.5, spatial_axis=0),  # Left-Right Flip
        transforms.RandFlipD(keys=['image'], prob=0.25, spatial_axis=1), # Anterior-Posterior Flip
        transforms.RandFlipD(keys=['image'], prob=0.25, spatial_axis=2), # Superior-Inferior Flip

        # 2. Random Affine Transformations
        transforms.RandAffined(
            keys=['image'],
            mode='bilinear',
            prob=0.5,
            rotate_range=(0.14, 0.14, 0.14),  # ~8 degrees
            scale_range=(0.05, 0.05, 0.05),  # +/- 5%
            translate_range=(5, 5, 5), # +/- 5 voxels
            padding_mode='zeros'
        ),
    ])
    # -------------------------------------


    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[dataset_df.split == 'train']
    # --- MODIFIED: Use training augmentations ---
    if args.use_augmentation:
        trainset = get_dataset_from_pd(train_df, train_transforms, args.cache_dir)
    else:
        trainset = get_dataset_from_pd(train_df, base_transforms, args.cache_dir)
    # ------------------------------------------

    train_sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(dataset=trainset,
                              sampler=train_sampler,
                              num_workers=args.num_workers,
                              batch_size=args.max_batch_size,
                              pin_memory=True)

    val_df = dataset_df[dataset_df.split == 'valid']
    # --- MODIFIED: Use original data for for validation ---
    valset = get_dataset_from_pd(val_df, base_transforms, args.cache_dir)
    # ------------------------------------------

    # --- Trainset_eval: No augmentation for evaluation of fixed samples from transet ---
    trainset_eval = get_dataset_from_pd(train_df, base_transforms, cache_dir=None)
    # ------------------------------------------

    val_sampler = DistributedSampler(valset, num_replicas=world_size, rank=rank, shuffle=False)
    val_batch_size = args.max_batch_size * 2
    val_loader = DataLoader(dataset=valset,
                            sampler=val_sampler,
                            num_workers=args.num_workers,
                            batch_size=val_batch_size,
                            pin_memory=True)

    train_sample_ids = list(range(min(args.num_samples_to_save, len(trainset))))
    val_sample_ids = list(range(min(args.num_samples_to_save, len(valset))))

    autoencoder = init_autoencoder(args.aekl_ckpt).to(device)
    discriminator = init_patch_discriminator(args.disc_ckpt).to(device)

    # --- MODIFIED: Controlled by the --use_checkpointing flag ---
    if args.use_checkpointing:
        if hasattr(autoencoder, 'use_checkpointing'):
            if rank == 0: print("Enabling activation checkpointing for the autoencoder.")
            autoencoder.use_checkpointing = True
        if hasattr(discriminator, 'use_checkpointing'):
            if rank == 0: print("Enabling activation checkpointing for the discriminator.")
            discriminator.use_checkpointing = True
    # -----------------------------------------------------------

    if rank == 0:
        print("Converting models to SyncBatchNorm for DDP training.")
    autoencoder = torch.nn.SyncBatchNorm.convert_sync_batchnorm(autoencoder)
    discriminator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(discriminator)

    autoencoder = DistributedDataParallel(autoencoder, device_ids=[rank])
    discriminator = DistributedDataParallel(discriminator, device_ids=[rank])

    adv_weight = 0.025
    perceptual_weight = 0.001
    kl_weight = 1e-7

    l1_loss_fn = L1Loss()
    kl_loss_fn = KLDivergenceLoss()
    adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perc_loss_fn = PerceptualLoss(spatial_dims=3, network_type="medicalnet_resnet50_23datasets", is_fake_3d=False).to(
            device)

    # Collect parameters from the autoencoder
    params_g = list(autoencoder.parameters())

    # --- ADDED: Initialize uncertainty-based loss wrapper if enabled --
    loss_wrapper = None
    if args.use_adaptive_loss:
        if rank == 0:
            print("Using self-adaptive loss weighting based on uncertainty.")
        loss_wrapper = UncertaintyLossWrapper(num_losses=4).to(device)
        # Wrap with DDP to ensure parameter synchronization across GPUs
        loss_wrapper = DistributedDataParallel(loss_wrapper, device_ids=[rank])
        # If using adaptive loss weighting, include its parameters
        params_g += list(loss_wrapper.parameters())

    # --- MODIFIED: redefine optimizer_g for self-adaptive loss weighting ---
    optimizer_g = torch.optim.Adam(params_g, lr=args.lr)
    # -----------------------------------------------------------------------
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr*args.lr_weight)

    gradacc_g = GradientAccumulation(actual_batch_size=args.max_batch_size, expect_batch_size=args.batch_size,
                                     loader_len=len(train_loader), optimizer=optimizer_g, grad_scaler=GradScaler(), max_norm=1.0)
    gradacc_d = GradientAccumulation(actual_batch_size=args.max_batch_size, expect_batch_size=args.batch_size,
                                     loader_len=len(train_loader), optimizer=optimizer_d, grad_scaler=GradScaler(), max_norm=1.0)

    # Keeps LR constant for the first half, then linearly decays to 0 for the second half.
    def lambda_rule(epoch):
        decay_start_epoch = args.n_epochs // 2
        if epoch < decay_start_epoch:
            return 1.0
        else:
            # Linearly decay from 1.0 to 0.0
            return 1.0 - (epoch - decay_start_epoch) / (args.n_epochs - decay_start_epoch)


    scheduler_g = LambdaLR(optimizer_g, lr_lambda=lambda_rule)
    scheduler_d = LambdaLR(optimizer_d, lr_lambda=lambda_rule)
    # ---------------------------------------

    # --- MODIFIED: Create separate loss accumulators for each logging scale ---
    train_loss_epoch = utils.AverageLoss()
    train_loss_update = utils.AverageLoss()
    train_loss_step = utils.AverageLoss()
    val_loss_epoch = utils.AverageLoss()
    val_loss_step = utils.AverageLoss()
    val_loss_half_step = utils.AverageLoss()
    # -------------------------------------------------------------------------
    writer = SummaryWriter() if rank == 0 else None

    total_step_counter = 0
    update_counter = 0
    valid_counter = 0

    # Best metrics
    best_val_gen = float('inf')
    best_val_disc = float('inf')

    for epoch in range(args.start_epoch, args.n_epochs):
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
                # --- MODIFIED: added self-adaptive loss weighting ---
                if args.use_adaptive_loss:
                    loss_g = loss_wrapper(rec_loss, per_loss, gen_loss, kld_loss)
                else:
                    loss_g = rec_loss + kld_loss + per_loss + gen_loss
                # -----------------------------------------------       
            gradacc_g.step(loss_g, step)

            with autocast(device_type='cuda', enabled=True):
                logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = discriminator(images.contiguous().detach())[-1]
                d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
                loss_d = adv_weight * discriminator_loss
            gradacc_d.step(loss_d, step)

            losses = {
                "Train_Epoch/Generator/reconstruction_loss": all_reduce_tensor(rec_loss),
                "Train_Epoch/Generator/perceptual_loss": all_reduce_tensor(per_loss),
                "Train_Epoch/Generator/adversarial_loss": all_reduce_tensor(gen_loss),
                "Train_Epoch/Generator/kl_regularization": all_reduce_tensor(kld_loss),
                "Train_Epoch/Discriminator/adversarial_loss": all_reduce_tensor(loss_d),
            }

            # --- DDP: Log Metrics ONLY on rank 0, using the synchronized tensors ---
            if rank == 0:
                # Add to all accumulators
                for name, loss_val in losses.items():
                    train_loss_epoch.put(name, loss_val.item())
                    train_loss_update.put(name.replace("Train_Epoch", "Train_Update"), loss_val.item())
                    train_loss_step.put(name.replace("Train_Epoch", "Train_Step_10"), loss_val.item())

                total_step_counter += 1
                if total_step_counter % 10 == 0:
                    log_step = total_step_counter // 10
                    train_loss_step.to_tensorboard(writer, log_step)
                    utils.tb_display_reconstruction(writer, log_step, 'Reconstruction/Train/per_10_step', epoch, images[0].detach().cpu(),
                                                    reconstruction[0].detach().cpu())

                # --- MODIFIED: Log Metrics ONLY on the update step ---
                if gradacc_g.should_step(step):
                    update_counter += 1
                    train_loss_update.to_tensorboard(writer, update_counter)
                    utils.tb_display_reconstruction(writer, update_counter, 'Reconstruction/Train/per_update', epoch,
                                                    images[0].detach().cpu(),
                                                    reconstruction[0].detach().cpu())
        # --- ADDED: Scheduler Step and LR Logging ---
        scheduler_g.step()
        scheduler_d.step()

        if rank == 0:
            current_lr = optimizer_g.param_groups[0]['lr']
            writer.add_scalar("Train_Epoch/Learning_Rate", current_lr, epoch)

            train_loss_epoch.to_tensorboard(writer, epoch)
            utils.tb_display_reconstruction(writer, epoch, 'Reconstruction/Train/per_epoch', epoch, images[0].detach().cpu(),
                                                    reconstruction[0].detach().cpu())

        autoencoder.eval()
        discriminator.eval()
        val_progress_bar = tqdm(enumerate(val_loader), total=len(val_loader), desc=f'Validation Epoch {epoch}', disable=(rank != 0))

        # For best-model tracking
        val_gen_sum = 0.0
        val_disc_sum = 0.0
        val_batches = 0

        with torch.no_grad():
            for i, batch in val_progress_bar:
                images = batch["image"].to(device)
                with autocast(device_type='cuda', enabled=True):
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

                val_losses = {
                    "Generator/reconstruction_loss": all_reduce_tensor(rec_loss),
                    "Generator/perceptual_loss": all_reduce_tensor(per_loss),
                    "Generator/adversarial_loss": all_reduce_tensor(gen_loss),
                    "Generator/kl_regularization": all_reduce_tensor(kld_loss),
                    "Discriminator/adversarial_loss": all_reduce_tensor(val_loss_d)
                }

                if rank == 0:
                    for name, loss_val in val_losses.items():
                        val_loss_epoch.put(f"Val_Epoch/{name}", loss_val.item())
                        val_loss_half_step.put(f"Val_Step_5/{name}", loss_val.item())
                        val_loss_step.put(f"Val_Step_10/{name}", loss_val.item())

                        valid_counter += 1
                        if valid_counter % 10 == 0:
                            log_step = valid_counter // 10
                            val_loss_step.to_tensorboard(writer, log_step)
                            utils.tb_display_reconstruction(writer, log_step, 'Reconstruction/Val/per_10_step', epoch,
                                                            images[0].detach().cpu(),
                                                            reconstruction[0].detach().cpu())

                        # --- MODIFIED: Log Metrics ONLY on the update step ---
                        if valid_counter % 5 == 0:
                            log_step = valid_counter // 5
                            val_loss_half_step.to_tensorboard(writer, log_step)
                            utils.tb_display_reconstruction(writer, log_step, 'Reconstruction/Val/per_5_step', epoch,
                                                            images[0].detach().cpu(), reconstruction[0].detach().cpu())

                    # Accumulate for best tracking
                    val_gen_total = (val_losses["Generator/reconstruction_loss"]
                                     + val_losses["Generator/kl_regularization"]
                                     + val_losses["Generator/perceptual_loss"]
                                     + val_losses["Generator/adversarial_loss"])
                    val_disc_total = val_losses["Discriminator/adversarial_loss"]
                    val_gen_sum += val_gen_total.item()
                    val_disc_sum += val_disc_total.item()
                    val_batches += 1

        if rank == 0:
            val_loss_epoch.to_tensorboard(writer, epoch)
            utils.tb_display_reconstruction(writer, epoch, 'Reconstruction/Val/per_epoch', epoch,
                                            images[0].detach().cpu(), reconstruction[0].detach().cpu())

        dist.barrier()

        # Best checkpoint saving (every epoch, rank 0)
        if rank == 0 and val_batches > 0:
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

        # Periodic checkpoint & image saving
        if (epoch + 1) % args.save_freq == 0 or epoch == args.n_epochs - 1:
            if rank == 0:
                torch.save(discriminator.module.state_dict(),
                           os.path.join(args.output_dir, f'discriminator-ep-{epoch}.pth'))
                torch.save(autoencoder.module.state_dict(), os.path.join(args.output_dir, f'autoencoder-ep-{epoch}.pth'))

            # All ranks participate in saving images.
            autoencoder.eval()
            with torch.no_grad():
                # --- Modified: make sure saved reconstructions are from transet_eval, not augmented data ---
                for split, ids, dataset in [('train', train_sample_ids, trainset_eval), ('valid', val_sample_ids, valset)]:
                # -------------------------------------------------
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