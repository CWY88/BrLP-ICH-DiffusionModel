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

from torch.nn import L1Loss
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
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

set_determinism(0)

if torch.cuda.is_available():
    torch.cuda.set_device(1)
DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def select_fixed_samples_by_patient(dataset, num_samples=100):
    sample_info = []
    seen_patients = set()
    for i in range(len(dataset)):
        if len(sample_info) >= num_samples:
            break
        sample = dataset[i]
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
    """
    加载固定样本（不应用数据增强）
    此函数专门用于评估数据集，因此所有样本形状应该一致
    """
    samples = []
    metas = []
    
    for idx in indices:
        try:
            sample = dataset[idx]
            image = sample['image']
            
            # 由于使用的是 base_transforms（无增强），所有样本应该有一致的形状
            samples.append(image)
            metas.append(sample['image'])
            
        except Exception as e:
            print(f"⚠️  Error loading sample {idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if len(samples) == 0:
        raise ValueError("No valid samples found!")
    
    # 检查形状一致性
    first_shape = samples[0].shape
    for i, s in enumerate(samples):
        if s.shape != first_shape:
            print(f"⚠️  WARNING: Sample {indices[i]} has shape {s.shape}, expected {first_shape}")
    
    return torch.stack(samples, dim=0).cpu(), metas


def save_reconstruction_in_batches(autoencoder, eval_dataset, fixed_indices, fixed_paths, 
                                   epoch, output_dir, device, mini_batch_size=4):
    """
    分批处理固定样本以避免 OOM
    
    Args:
        eval_dataset: 评估用数据集（不含数据增强）
    """
    autoencoder.eval()
    
    # 创建保存目录
    if epoch < 0:
        save_dir = os.path.join(output_dir, 'reconstructions', f'epoch_{epoch:04d}')
    else:
        save_dir = os.path.join(output_dir, 'reconstructions', f'epoch_{epoch:04d}')
    os.makedirs(save_dir, exist_ok=True)
    
    total_saved = 0
    
    with torch.no_grad():
        # 分批处理
        for i in range(0, len(fixed_indices), mini_batch_size):
            batch_indices = fixed_indices[i:i + mini_batch_size]
            batch_paths = fixed_paths[i:i + mini_batch_size] if fixed_paths else None
            
            # ✅ 从 eval_dataset 加载（不含增强）
            batch_samples, batch_metas = load_fixed_samples(eval_dataset, batch_indices)
            batch_samples = batch_samples.to(device)
            
            # 生成重建
            reconstructions, _, _ = autoencoder(batch_samples)
            
            # 立即移到 CPU
            reconstructions = reconstructions.cpu().float()
            
            # 保存当前批次（使用统一的 save_dir）
            batch_size = reconstructions.shape[0]
            for j in range(batch_size):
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
            
            total_saved += batch_size
            
            # 清理 GPU 内存
            del batch_samples, reconstructions
            torch.cuda.empty_cache()
    
    autoencoder.train()
    print(f"\n✓ Saved {total_saved} reconstruction samples for epoch {epoch}\n")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv',    required=True, type=str)
    parser.add_argument('--cache_dir',      required=False, default=None, type=str)
    parser.add_argument('--output_dir',     required=True, type=str)
    parser.add_argument('--aekl_ckpt',      default=None,  type=str)
    parser.add_argument('--disc_ckpt',      default=None,  type=str)
    parser.add_argument('--num_workers',    default=8,     type=int)
    parser.add_argument('--n_epochs',       default=1000,  type=int)
    parser.add_argument('--max_batch_size', default=1,     type=int)
    parser.add_argument('--batch_size',     default=16,    type=int)
    parser.add_argument('--lr',             default=1e-4,  type=float)
    parser.add_argument('--aug_p',          default=0.8,   type=float)
    parser.add_argument('--save_interval',  default=15,     type=int)
    parser.add_argument('--num_samples',    default=40,    type=int)
    parser.add_argument('--resume_epoch',   default=-1,    type=int,
                        help="从指定 epoch 的 checkpoint 恢复训练，-1 表示从头开始")
    parser.add_argument('--recon_batch_size', default=4,   type=int,
                        help="重建时的 mini-batch size，用于避免 OOM")
    args = parser.parse_args()
    
    # 初始化变量为None
    writer = None
    autoencoder = None
    discriminator = None
    train_loader = None
    trainset = None
    eval_trainset = None

    try:
        # 检查GPU可用性，如果有GPU则设置内存分配
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(0.9, device=1)

        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'reconstructions'), exist_ok=True)
        
        # 初始化TensorBoard writer
        writer = SummaryWriter(os.path.join(args.output_dir, 'tensorboard'))
        
        print("\n" + "=" * 60)
        print(f"Data Augmentation Configuration (prob={args.aug_p}):")
        print("=" * 60)
        print("✓ RandRotate90d: Random 90° rotations in 3D space")
        print("✓ RandFlipd: Random flips (left-right, front-back, top-bottom)")
        print("✓ RandAffined: Random affine (rotation ±15°, scale 0.9-1.1, translation)")
        print("✓ RandGaussianNoised: Light Gaussian noise (std=0.01)")
        print("=" * 60 + "\n")
        
        # ========================================
        # ✅ 关键修改：分离基础 transforms 和训练 transforms
        # ========================================
        
        # 1. 基础 transforms（不含数据增强）- 用于评估和固定样本重建
        base_transforms_fn = transforms.Compose([
            transforms.CopyItemsD(keys={'image_path'}, names=['image']),
            transforms.LoadImageD(image_only=False, keys=['image']),
            transforms.EnsureChannelFirstD(keys=['image']),
            transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
            transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
            transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
        ])
        
        # 2. 训练 transforms（包含数据增强）- 用于训练
        train_transforms_fn = transforms.Compose([
            # 基础预处理 (保持不变)
            transforms.CopyItemsD(keys={'image_path'}, names=['image']),
            transforms.LoadImageD(image_only=False, keys=['image']),
            transforms.EnsureChannelFirstD(keys=['image']),
            transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
            transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
            
            # ========================================
            # 物理数据增广 (训练时动态应用)
            # ========================================
            # 1. 随机 90° 旋转 (在三个平面上)
            transforms.RandRotate90d(
                keys=['image'],
                prob=args.aug_p,
                spatial_axes=(0, 1),  # 在 xy 平面旋转
            ),
            transforms.RandRotate90d(
                keys=['image'],
                prob=args.aug_p,
                spatial_axes=(0, 2),  # 在 xz 平面旋转
            ),
            transforms.RandRotate90d(
                keys=['image'],
                prob=args.aug_p,
                spatial_axes=(1, 2),  # 在 yz 平面旋转
            ),
            
            # 2. 随机翻转 (左右、前后、上下)
            transforms.RandFlipd(
                keys=['image'],
                prob=args.aug_p,
                spatial_axis=0,  # 左右翻转
            ),
            transforms.RandFlipd(
                keys=['image'],
                prob=args.aug_p,
                spatial_axis=1,  # 前后翻转
            ),
            transforms.RandFlipd(
                keys=['image'],
                prob=args.aug_p,
                spatial_axis=2,  # 上下翻转
            ),
            
            # 3. 随机仿射变换 (小幅度旋转、缩放、平移)
            transforms.RandAffined(
                keys=['image'],
                prob=args.aug_p,
                rotate_range=(0.26, 0.26, 0.26),  # ±15° (0.26 rad)
                scale_range=(0.1, 0.1, 0.1),       # 缩放范围 0.9-1.1
                translate_range=(10, 10, 10),       # 平移 ±10 体素
                mode='bilinear',
                padding_mode='zeros',
            ),
            
            # 4. 轻微高斯噪声 (增加鲁棒性)
            transforms.RandGaussianNoised(
                keys=['image'],
                prob=args.aug_p * 0.5,  # 降低噪声应用概率
                mean=0.0,
                std=0.01,  # 轻微噪声
            ),
            
            # 归一化到 [0, 1] (保持不变，放在最后)
            transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
        ])

        dataset_df = pd.read_csv(args.dataset_csv)
        train_df = dataset_df[dataset_df.split == 'train']
        
        # ========================================
        # ✅ 创建两个数据集实例
        # ========================================
        # 训练数据集（带增强）
        trainset = get_dataset_from_pd(train_df, train_transforms_fn, args.cache_dir)
        
        # 评估数据集（不带增强）- 用于固定样本重建
        eval_trainset = get_dataset_from_pd(train_df, base_transforms_fn, args.cache_dir)
        
        print(f"\n✓ Created training dataset with augmentation: {len(trainset)} samples")
        print(f"✓ Created evaluation dataset without augmentation: {len(eval_trainset)} samples\n")
        
        # 创建数据加载器，用于在训练期间批量加载数据（使用带增强的数据集）
        train_loader = DataLoader(
            dataset=trainset,
            num_workers=args.num_workers,
            batch_size=args.max_batch_size,
            shuffle=True,
            persistent_workers=(args.num_workers > 0),
            pin_memory=True
        )
        
        # 初始化自编码器（加载预训练模型），判别器和生成器优化器
        autoencoder = init_autoencoder(args.aekl_ckpt).to(DEVICE)
        discriminator = init_patch_discriminator(args.disc_ckpt).to(DEVICE)

        # ✅ 只初始化一次
        perceptual_loss_fn = PerceptualLoss(
            spatial_dims=3, network_type="squeeze", 
            is_fake_3d=True, fake_3d_ratio=0.2
        ).to(DEVICE)
        perceptual_loss_fn.eval()

        optimizer_g = torch.optim.Adam(autoencoder.parameters(), lr=args.lr)
        optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)
        
        # 初始化生成器的梯度累积
        gradacc_g = GradientAccumulation(
            actual_batch_size=args.max_batch_size,
            expect_batch_size=args.batch_size,
            loader_len=len(train_loader),
            optimizer=optimizer_g,
            grad_scaler=GradScaler()
        )
        
        # 初始化判别器的梯度累积
        gradacc_d = GradientAccumulation(
            actual_batch_size=args.max_batch_size,
            expect_batch_size=args.batch_size,
            loader_len=len(train_loader),
            optimizer=optimizer_d,
            grad_scaler=GradScaler()
        )

        # 初始化对抗损失函数
        adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")
        adv_weight = 0.01  # 从 0.025 改为 0.01
        
        # ✅ Resume training
        start_epoch = 0
        if args.resume_epoch >= 0:
            ae_path = os.path.join(args.output_dir, f'autoencoder-ep-{args.resume_epoch}.pth')
            disc_path = os.path.join(args.output_dir, f'discriminator-ep-{args.resume_epoch}.pth')
            if os.path.exists(ae_path) and os.path.exists(disc_path):
                autoencoder.load_state_dict(torch.load(ae_path, map_location=DEVICE))
                discriminator.load_state_dict(torch.load(disc_path, map_location=DEVICE))
                start_epoch = args.resume_epoch + 1
                print(f"✓ Resumed training from epoch {args.resume_epoch}")
            else:
                print(f"✗ Resume checkpoints not found at epoch {args.resume_epoch}, starting from scratch")

        # ========================================
        # ✅ 从评估数据集中选择固定样本
        # ========================================
        print("\n" + "=" * 60)
        print("Selecting fixed samples for reconstruction tracking...")
        print("=" * 60)
        selected_sample_info = select_fixed_samples_by_patient(eval_trainset, args.num_samples)
        fixed_indices = [info['index'] for info in selected_sample_info]
        fixed_paths = [info['path'] for info in selected_sample_info]
        print(f"Selected {len(fixed_indices)} fixed samples from unique patients")

        # ✅ 保存初始重建图像（使用评估数据集）
        print("\n" + "=" * 60)
        print("Saving initial reconstructions (before training)...")
        print("=" * 60)
        save_reconstruction_in_batches(
            autoencoder=autoencoder,
            eval_dataset=eval_trainset,  # ✅ 使用评估数据集
            fixed_indices=fixed_indices,
            fixed_paths=fixed_paths,
            epoch=-1,
            output_dir=args.output_dir,
            device=DEVICE,
            mini_batch_size=args.recon_batch_size
        )

        print("\n" + "=" * 60)
        print("Starting training...")
        print("=" * 60)

        total_counter = 0
        if args.resume_epoch >= 0:
            total_counter = args.resume_epoch * len(train_loader)

        for epoch in range(start_epoch, args.n_epochs):
            autoencoder.train()
            discriminator.train()

            progress_bar = tqdm(enumerate(train_loader), total=len(train_loader))
            progress_bar.set_description(f'Epoch {epoch}')

            for step, batch in progress_bar:
                with autocast(enabled=True):
                    images = batch["image"].to(DEVICE, non_blocking=True)
                    # reconstruction: 重建图像； z_mu: 潜在均值； z_sigma: 潜在标准差
                    reconstruction, z_mu, z_sigma = autoencoder(images)
                    
                    # rec_loss: 重建损失
                    rec_loss = L1Loss()(reconstruction.float(), images.float())
                    
                    # kld_loss: KL 散度损失
                    kld_loss = 1e-7 * KLDivergenceLoss()(z_mu, z_sigma)
                    
                    # per_loss: 感知损失
                    per_loss = 0.001 * perceptual_loss_fn(reconstruction.float(), images.float())
                    
                    # 判别器对重建图像的预测
                    logits_fake = discriminator(reconstruction.contiguous().float())[-1]
                    
                    # gen_loss: 生成器对抗损失
                    gen_loss = adv_weight * PatchAdversarialLoss(criterion="least_squares")(
                        logits_fake, target_is_real=True, for_discriminator=False
                    )
                    
                    loss_g = rec_loss + kld_loss + per_loss + gen_loss
                
                # ✅ 手动处理梯度累积 + 裁剪
                gradacc_g.grad_scaler.scale(loss_g).backward()

                if gradacc_g.should_step(step):
                    gradacc_g.grad_scaler.unscale_(optimizer_g)
                    torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), max_norm=1.0)
                    gradacc_g.grad_scaler.step(optimizer_g)
                    gradacc_g.grad_scaler.update()
                    optimizer_g.zero_grad()

                # 判别器损失
                with autocast(enabled=True):
                    logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                    d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                    logits_real = discriminator(images.contiguous().detach())[-1]
                    d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                    discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
                    loss_d = adv_weight * discriminator_loss
                
                # ✅ 手动处理梯度累积 + 裁剪
                gradacc_d.grad_scaler.scale(loss_d).backward()

                if gradacc_d.should_step(step):
                    gradacc_d.grad_scaler.unscale_(optimizer_d)
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
                    gradacc_d.grad_scaler.step(optimizer_d)
                    gradacc_d.grad_scaler.update()
                    optimizer_d.zero_grad()
                
                # Logging
                avgloss = utils.AverageLoss()
                avgloss.put('Generator/reconstruction_loss',    rec_loss.item())
                avgloss.put('Generator/perceptual_loss',        per_loss.item())
                avgloss.put('Generator/adverarial_loss',        gen_loss.item())
                avgloss.put('Generator/kl_regularization',      kld_loss.item())                    
                avgloss.put('Discriminator/adverarial_loss',    loss_d.item())
                    
                if total_counter % 10 == 0:
                    step_log = total_counter // 10
                    avgloss.to_tensorboard(writer, step_log)
                    utils.tb_display_reconstruction(writer, step_log, 'Reconstruction/Train', images[0].detach().cpu(), reconstruction[0].detach().cpu())
                
                total_counter += 1

            # ========================================
            # ✅ 定期保存重建图像（使用评估数据集）
            # ========================================
            if epoch % args.save_interval == 0 or epoch == args.n_epochs - 1:
                print(f"\n{'=' * 60}")
                print(f"Saving reconstructions for epoch {epoch}...")
                print(f"{'=' * 60}")
                
                save_reconstruction_in_batches(
                    autoencoder=autoencoder,
                    eval_dataset=eval_trainset,  # ✅ 使用评估数据集
                    fixed_indices=fixed_indices,
                    fixed_paths=fixed_paths,
                    epoch=epoch,
                    output_dir=args.output_dir,
                    device=DEVICE,
                    mini_batch_size=args.recon_batch_size
                )

            # 保存 checkpoint
            torch.save(discriminator.state_dict(),
                       os.path.join(args.output_dir, f'discriminator-ep-{epoch}.pth'))
            torch.save(autoencoder.state_dict(),
                       os.path.join(args.output_dir, f'autoencoder-ep-{epoch}.pth'))
            print(f"✓ Model checkpoints saved for epoch {epoch}\n")

        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\n{'=' * 60}")
        print(f"Training failed with error:")
        print(f"{'=' * 60}")
        print(f"{e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # ✅ 最终清理
        if writer is not None:
            writer.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()