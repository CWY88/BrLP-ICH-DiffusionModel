import torch
import os
import numpy as np
import pandas as pd
import nibabel as nib
import argparse
from tqdm import tqdm
from monai import transforms
from monai.data import MetaTensor
from monai.utils import set_determinism

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from torch.nn import L1Loss
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from generative.losses import PerceptualLoss, PatchAdversarialLoss
from torch.utils.tensorboard import SummaryWriter

from brlp import const
from brlp import utils
from brlp import (
    KLDivergenceLoss, GradientAccumulation,
    init_autoencoder, init_patch_discriminator,
    get_dataset_from_pd
)

import matplotlib

matplotlib.use('Agg')


# --- DDP Setup and Utility Functions ---
def setup_ddp(rank, world_size):
    import os
    
    # 设置必需的环境变量
    os.environ['MASTER_ADDR'] = 'localhost'  # 单机训练使用localhost
    os.environ['MASTER_PORT'] = '12355'      # 可以是任何空闲端口
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def select_fixed_samples_by_patient(dataset, num_samples=100):
    sample_info = []
    seen_patients = set()
    for i in range(len(dataset.data)):
        if len(sample_info) >= num_samples:
            break
        sample = dataset.data[i]
        if 'image_path' in sample:
            path = sample['image_path']
            filename = os.path.basename(path)
            patient_id = filename.split('-')[0]
            if patient_id not in seen_patients:
                sample_info.append({
                    'index': i,
                    'path': path,
                    'patient_id': patient_id,
                    'filename': filename
                })
                seen_patients.add(patient_id)
                if is_main_process():
                    print(f"Selected patient {patient_id}: {filename}")
    return sample_info


def save_nifti_with_header(volume, save_path, reference_meta):
    if isinstance(volume, torch.Tensor):
        volume = volume.detach().cpu().float().numpy()
    else:
        volume = np.asarray(volume, dtype=np.float32)
    if len(volume.shape) == 4:
        volume = volume[0]
    if isinstance(reference_meta, MetaTensor) and reference_meta.affine is not None:
        affine = reference_meta.affine.cpu().numpy()
    else:
        affine = np.eye(4)
    nii_img = nib.Nifti1Image(volume, affine)
    nib.save(nii_img, save_path)


def save_reconstruction_samples(reconstructions, image_metas,
                                epoch, sample_paths=None, save_dir=None, output_dir=None):
    if save_dir is None:
        if output_dir is None:
            save_dir = f'reconstructions/epoch_{epoch:04d}'
        else:
            save_dir = os.path.join(output_dir, 'reconstructions', f'epoch_{epoch:04d}')
    os.makedirs(save_dir, exist_ok=True)
    if isinstance(reconstructions, torch.Tensor):
        reconstructions = reconstructions.cpu().float()
    batch_size = reconstructions.shape[0]
    for i in range(batch_size):
        sample_name = f'sample_{i:02d}'
        if sample_paths and i < len(sample_paths):
            base_name = os.path.basename(sample_paths[i]).split('.')[0]
            patient_id = base_name.split('-')[0]
            sample_name = f'{patient_id}_sample_{i:02d}'
        reference_meta = image_metas[i]
        save_nifti_with_header(
            reconstructions[i],
            os.path.join(save_dir, f'{sample_name}_reconstruction.nii.gz'),
            reference_meta
        )
        print(f"Saved {sample_name}_reconstruction: shape {tuple(reconstructions[i].shape)}")
    print(f"\nSaved {batch_size} reconstruction samples for epoch {epoch}\n")


def load_fixed_samples(dataset, indices):
    samples = []
    metas = []
    for idx in indices:
        sample = dataset[idx]
        samples.append(sample['image'])
        metas.append(sample['image'])
    return torch.stack(samples, dim=0).cpu(), metas


def save_reconstruction_in_batches(autoencoder, dataset, fixed_indices, fixed_paths, epoch, output_dir, device,
                                   mini_batch_size, split='train'):
    if not is_main_process(): return
    model_to_eval = autoencoder.module if isinstance(autoencoder, DistributedDataParallel) else autoencoder
    model_to_eval.eval()

    save_dir = os.path.join(output_dir, 'reconstructions', split, f'epoch_{epoch:04d}')
    os.makedirs(save_dir, exist_ok=True)

    total_saved = 0
    with torch.no_grad():
        for i in range(0, len(fixed_indices), mini_batch_size):
            batch_indices = fixed_indices[i:i + mini_batch_size]
            batch_paths = fixed_paths[i:i + mini_batch_size] if fixed_paths else None

            batch_samples, batch_metas = load_fixed_samples(dataset, batch_indices)
            batch_samples = batch_samples.to(device)

            reconstructions, _, _ = model_to_eval(batch_samples)
            reconstructions = reconstructions.cpu().float()

            for j in range(reconstructions.shape[0]):
                sample_idx = i + j
                sample_name = f'sample_{sample_idx:02d}'
                if batch_paths and j < len(batch_paths):
                    base_name = os.path.basename(batch_paths[j]).split('.')[0]
                    patient_id = base_name.split('-')[0]
                    sample_name = f'{patient_id}_sample_{sample_idx:02d}'

                reference_meta = batch_metas[j]
                save_nifti_with_header(
                    reconstructions[j],
                    os.path.join(save_dir, f'{sample_name}_reconstruction.nii.gz'),
                    reference_meta
                )
                print(f"Saved {sample_name}_reconstruction: shape {tuple(reconstructions[j].shape)}")

            total_saved += reconstructions.shape[0]
            del batch_samples, reconstructions
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"\n✓ Saved {total_saved} reconstruction samples for epoch {epoch} from {split} set.\n")


# --- Validation Function ---
def validate_epoch(autoencoder, val_loader, perceptual_loss_fn, kl_loss_fn, l1_loss_fn, perceptual_weight, kl_weight,
                   device):
    model_to_eval = autoencoder.module if isinstance(autoencoder, DistributedDataParallel) else autoencoder
    model_to_eval.eval()

    val_rec_loss = 0.0
    val_per_loss = 0.0
    val_kld_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False, disable=not is_main_process()):
            images = batch["image"].to(device, non_blocking=True)

            with autocast(device_type='cuda', enabled=True):
                reconstruction, z_mu, z_sigma = model_to_eval(images)

                rec_loss = l1_loss_fn(reconstruction.float(), images.float())
                per_loss = perceptual_weight * perceptual_loss_fn(reconstruction.float(), images.float())
                kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)

            val_rec_loss += rec_loss.item()
            val_per_loss += per_loss.item()
            val_kld_loss += kld_loss.item()

    # Average losses across all validation batches
    num_batches = len(val_loader)
    avg_rec_loss = val_rec_loss / num_batches if num_batches > 0 else 0
    avg_per_loss = val_per_loss / num_batches if num_batches > 0 else 0
    avg_kld_loss = val_kld_loss / num_batches if num_batches > 0 else 0
    return avg_rec_loss, avg_per_loss, avg_kld_loss


def main(rank, world_size, args):
    # DDP Initialization
    setup_ddp(rank, world_size)
    device = torch.device(f'cuda:{rank}')
    set_determinism(0)

    writer = SummaryWriter(os.path.join(args.output_dir, 'tensorboard')) if is_main_process() else None

    try:
        if is_main_process():
            os.makedirs(args.output_dir, exist_ok=True)
            os.makedirs(os.path.join(args.output_dir, 'reconstructions'), exist_ok=True)

        transforms_fn = transforms.Compose([
            transforms.CopyItemsD(keys=['image_path'], names=['image']),
            transforms.LoadImageD(image_only=False, keys=['image']),
            transforms.EnsureChannelFirstD(keys=['image']),
            transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
            transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
            transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
        ])

        dataset_df = pd.read_csv(args.dataset_csv)
        train_df = dataset_df[dataset_df.split == 'train']
        trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)

        val_df = dataset_df[dataset_df.split == 'valid']
        valset = get_dataset_from_pd(val_df, transforms_fn, args.cache_dir)

        train_sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(valset, num_replicas=world_size, rank=rank, shuffle=False)

        train_loader = DataLoader(
            dataset=trainset,
            num_workers=args.num_workers,
            batch_size=args.max_batch_size,
            sampler=train_sampler,
            pin_memory=True
        )
        val_loader = DataLoader(
            dataset=valset,
            num_workers=args.num_workers,
            batch_size=args.max_batch_size,
            sampler=val_sampler,
            pin_memory=True
        )

        autoencoder = init_autoencoder(args.aekl_ckpt).to(device)
        # --- Memory Optimization: Enable Gradient Checkpointing ---
        # autoencoder.use_checkpointing=True

        discriminator = init_patch_discriminator(args.disc_ckpt).to(device)

        # --- FIX: Only use SyncBatchNorm when on GPU ---
        if is_main_process():
            print("Converting models to SyncBatchNorm for DDP GPU training.")
        autoencoder = torch.nn.SyncBatchNorm.convert_sync_batchnorm(autoencoder)
        discriminator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(discriminator)

        autoencoder = DistributedDataParallel(autoencoder, device_ids=[rank])
        discriminator = DistributedDataParallel(discriminator, device_ids=[rank])

        adv_weight = 0.01
        perceptual_weight = 0.001
        kl_weight = 1e-7

        perceptual_loss_fn = PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True,
                                            fake_3d_ratio=0.2).to(device)
        perceptual_loss_fn.eval()
        for param in perceptual_loss_fn.parameters():
            param.requires_grad = False
            
        l1_loss_fn = L1Loss()
        kl_loss_fn = KLDivergenceLoss()
        adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

        optimizer_g = torch.optim.Adam(autoencoder.parameters(), lr=args.lr)
        optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)

        grad_scaler_g = GradScaler()
        grad_scaler_d = GradScaler()

        accumulation_steps = args.batch_size // (args.max_batch_size * world_size)
        if is_main_process():
            print(
                f"Effective batch size: {args.batch_size} | Physical batch size per GPU: {args.max_batch_size} | Accumulation steps: {accumulation_steps}")

        # ✅ Resume training
        start_epoch = 0
        if args.resume_epoch >= 0:
            ae_path = os.path.join(args.output_dir, f'autoencoder-ep-{args.resume_epoch}.pth')
            disc_path = os.path.join(args.output_dir, f'discriminator-ep-{args.resume_epoch}.pth')
            if os.path.exists(ae_path) and os.path.exists(disc_path):
                autoencoder.module.load_state_dict(torch.load(ae_path, map_location=device))
                discriminator.module.load_state_dict(torch.load(disc_path, map_location=device))
                start_epoch = args.resume_epoch + 1
                if is_main_process():
                    print(f"✓ Resumed training from epoch {args.resume_epoch}")
            elif is_main_process():
                print(f"✗ Resume checkpoints not found at epoch {args.resume_epoch}, starting from scratch")
        dist.barrier()

        # 固定样本选择并同步到所有进程
        if is_main_process():
            print("\n" + "=" * 60)
            print("Selecting fixed samples for reconstruction tracking...")
            print("=" * 60)
            selected_sample_info = select_fixed_samples_by_patient(trainset, args.num_samples)
            fixed_indices = [info['index'] for info in selected_sample_info]
            fixed_paths = [info['path'] for info in selected_sample_info]

            selected_sample_info_val = select_fixed_samples_by_patient(valset, args.num_samples)
            fixed_indices_val = [info['index'] for info in selected_sample_info_val]
            fixed_paths_val = [info['path'] for info in selected_sample_info_val]
            print(f"Selected {len(fixed_indices)} train and {len(fixed_indices_val)} val samples.")
            
            # 转换为 tensor 准备广播
            fixed_indices_tensor = torch.tensor(fixed_indices, dtype=torch.long, device=device)
            fixed_indices_val_tensor = torch.tensor(fixed_indices_val, dtype=torch.long, device=device)
            num_train_samples = torch.tensor([len(fixed_indices)], dtype=torch.long, device=device)
            num_val_samples = torch.tensor([len(fixed_indices_val)], dtype=torch.long, device=device)
        else:
            # 其他进程创建空 tensor
            num_train_samples = torch.zeros(1, dtype=torch.long, device=device)
            num_val_samples = torch.zeros(1, dtype=torch.long, device=device)
        
        # 广播样本数量
        dist.broadcast(num_train_samples, src=0)
        dist.broadcast(num_val_samples, src=0)
        
        if not is_main_process():
            # 其他进程根据广播的数量创建 tensor
            fixed_indices_tensor = torch.zeros(num_train_samples.item(), dtype=torch.long, device=device)
            fixed_indices_val_tensor = torch.zeros(num_val_samples.item(), dtype=torch.long, device=device)
        
        # 广播固定样本索引
        dist.broadcast(fixed_indices_tensor, src=0)
        dist.broadcast(fixed_indices_val_tensor, src=0)
        
        # 转换回 list
        fixed_indices = fixed_indices_tensor.cpu().tolist()
        fixed_indices_val = fixed_indices_val_tensor.cpu().tolist()
        
        # 对于 paths，非主进程设置为 None（因为只有主进程需要保存）
        if not is_main_process():
            fixed_paths = None
            fixed_paths_val = None

        if is_main_process():
            # ✅ 保存初始重建图像（使用分批处理）
            print("\n" + "=" * 60)
            print("Saving initial reconstructions (before training)...")
            print("=" * 60)
            save_reconstruction_in_batches(
                autoencoder=autoencoder,
                dataset=trainset,
                fixed_indices=fixed_indices,
                fixed_paths=fixed_paths,
                epoch=-1,
                output_dir=args.output_dir,
                device=device,
                mini_batch_size=args.recon_batch_size,
                split='train'
            )
            save_reconstruction_in_batches(
                autoencoder=autoencoder,
                dataset=valset,
                fixed_indices=fixed_indices_val,
                fixed_paths=fixed_paths_val,
                epoch=-1,
                output_dir=args.output_dir,
                device=device,
                mini_batch_size=args.recon_batch_size,
                split='valid'
            )
            print("\n" + "=" * 60 + "\nStarting training...\n" + "=" * 60)
        
        dist.barrier()

        total_counter = start_epoch * len(train_loader)

        for epoch in range(start_epoch, args.n_epochs):
            autoencoder.train()
            discriminator.train()
            train_sampler.set_epoch(epoch)  # Important for shuffling in DDP

            progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), disable=not is_main_process())
            progress_bar.set_description(f'Epoch {epoch}')

            for step, batch in progress_bar:
                with autocast(device_type='cuda', enabled=True):
                    images = batch["image"].to(device, non_blocking=True)
                    reconstruction, z_mu, z_sigma = autoencoder(images)
                    rec_loss = l1_loss_fn(reconstruction.float(), images.float())
                    kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)
                    per_loss = perceptual_weight * perceptual_loss_fn(reconstruction.float(), images.float())
                    logits_fake = discriminator(reconstruction.contiguous().float())[-1]
                    gen_loss = adv_weight * adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)
                    loss_g = (rec_loss + kld_loss + per_loss + gen_loss) / accumulation_steps
                grad_scaler_g.scale(loss_g).backward()

                with autocast(device_type='cuda', enabled=True):
                    logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                    d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                    logits_real = discriminator(images.contiguous().detach())[-1]
                    d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                    discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
                    loss_d = (adv_weight * discriminator_loss) / accumulation_steps
                grad_scaler_d.scale(loss_d).backward()

                if (step + 1) % accumulation_steps == 0:
                    grad_scaler_g.unscale_(optimizer_g)
                    torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), max_norm=1.0)
                    grad_scaler_g.step(optimizer_g)
                    grad_scaler_g.update()
                    optimizer_g.zero_grad()

                    grad_scaler_d.unscale_(optimizer_d)
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
                    grad_scaler_d.step(optimizer_d)
                    grad_scaler_d.update()
                    optimizer_d.zero_grad()

                if is_main_process() and total_counter % 10 == 0:
                    step_log = total_counter // 10
                    writer.add_scalar('Train/Generator/reconstruction_loss', rec_loss.item(), step_log)
                    writer.add_scalar('Train/Generator/perceptual_loss', per_loss.item(), step_log)
                    writer.add_scalar('Train/Generator/adversarial_loss', gen_loss.item(), step_log)
                    writer.add_scalar('Train/Generator/kl_regularization', kld_loss.item(), step_log)
                    writer.add_scalar('Train/Discriminator/adversarial_loss', (loss_d * accumulation_steps).item(),
                                      step_log)
                    utils.tb_display_reconstruction(writer, step_log, 'Reconstruction/Train', images[0].detach().cpu(),
                                                    reconstruction[0].detach().cpu())

                total_counter += 1
                
            # --- Validation and Checkpointing ---
            val_rec, val_per, val_kld = validate_epoch(autoencoder, val_loader, perceptual_loss_fn, kl_loss_fn,
                                                       l1_loss_fn,
                                                       perceptual_weight, kl_weight, device)
            val_losses = torch.tensor([val_rec, val_per, val_kld], device=device)
            dist.all_reduce(val_losses, op=dist.ReduceOp.AVG)
            avg_val_rec, avg_val_per, avg_val_kld = val_losses.cpu().numpy()

            dist.barrier()  # Sync before main process saves

            if is_main_process():
                # 使用 step_log 作为统一时间轴
                step_log = total_counter // 10
                
                print(
                    f"\nEpoch {epoch} Validation - Rec: {avg_val_rec:.6f}, Per: {avg_val_per:.6f}, KLD: {avg_val_kld:.6f}")
                writer.add_scalar('Validation/reconstruction_loss', avg_val_rec, step_log)
                writer.add_scalar('Validation/perceptual_loss', avg_val_per, step_log)
                writer.add_scalar('Validation/kl_regularization', avg_val_kld, step_log)
                
                # === Add Validation Reconstruction to TensorBoard ===
                model_to_eval = autoencoder.module if isinstance(autoencoder, DistributedDataParallel) else autoencoder
                model_to_eval.eval()
                with torch.no_grad():
                    # Take first batch from val_loader
                    val_batch = next(iter(val_loader))
                    val_images = val_batch["image"].to(device)
                    val_reconstruction, _, _ = model_to_eval(val_images)

                    utils.tb_display_reconstruction(
                        writer,
                        step_log,
                        'Reconstruction/Valid',
                        val_images[0].detach().cpu(),
                        val_reconstruction[0].detach().cpu()
                    )

                # ✅ 定期保存重建图像（使用分批处理）
                if epoch % args.save_interval == 0 or epoch == args.n_epochs - 1:
                    print(f"\n{'=' * 60}")
                    print(f"Saving reconstructions for epoch {epoch}...")
                    print(f"{'=' * 60}")

                    save_reconstruction_in_batches(
                        autoencoder=autoencoder,
                        dataset=trainset,
                        fixed_indices=fixed_indices,
                        fixed_paths=fixed_paths,
                        epoch=epoch,
                        output_dir=args.output_dir,
                        device=device,
                        mini_batch_size=args.recon_batch_size,
                        split='train'
                    )

                    save_reconstruction_in_batches(
                        autoencoder=autoencoder,
                        dataset=valset,
                        fixed_indices=fixed_indices_val,
                        fixed_paths=fixed_paths_val,
                        epoch=epoch,
                        output_dir=args.output_dir,
                        device=device,
                        mini_batch_size=args.recon_batch_size,
                        split='valid'
                    )

                # Save checkpoint on main process
                torch.save(discriminator.module.state_dict(),
                           os.path.join(args.output_dir, f'discriminator-ep-{epoch}.pth'))
                torch.save(autoencoder.module.state_dict(),
                           os.path.join(args.output_dir, f'autoencoder-ep-{epoch}.pth'))
                print(f"✓ Model checkpoints saved for epoch {epoch}\n")

            dist.barrier()

        if is_main_process():
            print("\n" + "=" * 60 + "\nTraining completed successfully!\n" + "=" * 60)

    except Exception as e:
        if is_main_process():
            print(f"\n{'=' * 60}\nTraining failed with error:\n{'=' * 60}\n{e}")
            import traceback
            traceback.print_exc()

    finally:
        if writer is not None:
            writer.close()
        cleanup_ddp()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', required=True, type=str, help="Path to the dataset CSV file.")
    parser.add_argument('--cache_dir', default=None, type=str, help="Directory to cache preprocessed data.")
    parser.add_argument('--output_dir', required=True, type=str, help="Directory to save models and logs.")
    parser.add_argument('--aekl_ckpt', default=None, type=str, help="Path to a pre-trained autoencoder checkpoint.")
    parser.add_argument('--disc_ckpt', default=None, type=str, help="Path to a pre-trained discriminator checkpoint.")
    parser.add_argument('--num_workers', default=8, type=int, help="Number of workers for DataLoader.")
    parser.add_argument('--n_epochs', default=1000, type=int, help="Total number of training epochs.")
    parser.add_argument('--max_batch_size', default=2, type=int, help="Physical batch size per GPU per step.")
    parser.add_argument('--batch_size', default=16, type=int, help="Effective batch size after gradient accumulation.")
    parser.add_argument('--lr', default=1e-4, type=float, help="Learning rate.")
    parser.add_argument('--save_interval', default=15, type=int, help="Epoch interval to save checkpoints.")
    parser.add_argument('--num_samples', default=40, type=int, help="Number of fixed samples for visualization.")
    parser.add_argument('--resume_epoch', default=-1, type=int, help="Epoch to resume from. -1 starts from scratch.")
    parser.add_argument('--recon_batch_size', default=4, type=int,
                        help="Batch size for saving reconstruction samples to avoid OOM.")
    args = parser.parse_args()

    world_size = torch.cuda.device_count()
    if world_size > 1:
        import torch.multiprocessing as mp

        print(f"Spawning {world_size} processes for DDP training.")
        mp.spawn(main, args=(world_size, args), nprocs=world_size, join=True)
    else:
        print("Running on a single GPU.")
        main(0, 1, args)