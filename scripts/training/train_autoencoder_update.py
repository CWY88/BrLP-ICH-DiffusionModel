# import os
# import argparse
# import warnings

# import numpy as np
# import pandas as pd
# import torch
# from tqdm import tqdm
# from monai import transforms
# from monai.utils import set_determinism
# import nibabel as nib

# from torch.nn import L1Loss
# from torch.utils.data import DataLoader
# from torch.cuda.amp import autocast, GradScaler
# from generative.losses import PerceptualLoss, PatchAdversarialLoss
# from torch.utils.tensorboard import SummaryWriter

# from brlp import const
# from brlp import utils
# from brlp import (
#     KLDivergenceLoss, GradientAccumulation,
#     init_autoencoder, init_patch_discriminator,
#     get_dataset_from_pd  
# )


# set_determinism(0)
# DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# def select_fixed_samples_by_patient(dataset, num_samples=100):
#     """选择固定样本，确保来自不同病人"""
#     sample_info = []
#     seen_patients = set()
    
#     for i in range(len(dataset)):
#         if len(sample_info) >= num_samples:
#             break
            
#         sample = dataset[i]
#         if 'image_path' in sample:
#             path = sample['image_path']
#             filename = os.path.basename(path)
#             patient_id = filename.split('-')[0]
            
#             if patient_id not in seen_patients:
#                 sample_info.append({
#                     'index': i,
#                     'path': path,
#                     'patient_id': patient_id,
#                     'filename': filename
#                 })
#                 seen_patients.add(patient_id)
#                 print(f"Selected patient {patient_id}: {filename}")
    
#     return sample_info


# def save_as_nifti(original_3d, recon_3d, save_dir, sample_name):
#     """保存为NIfTI格式"""
#     if len(original_3d.shape) == 4:  # (C, H, W, D)
#         original = original_3d[0]
#         recon = recon_3d[0]
#     else:
#         original = original_3d
#         recon = recon_3d
    
#     # NIfTI使用(X, Y, Z)顺序，需要转置
#     original_nii = nib.Nifti1Image(original.transpose(2, 1, 0), np.eye(4))
#     recon_nii = nib.Nifti1Image(recon.transpose(2, 1, 0), np.eye(4))
    
#     # 保存压缩格式
#     nib.save(original_nii, os.path.join(save_dir, f'{sample_name}_original.nii.gz'))
#     nib.save(recon_nii, os.path.join(save_dir, f'{sample_name}_reconstruction.nii.gz'))


# def save_3d_reconstruction_samples(images, reconstructions, epoch, sample_paths=None):
#     """保存3D重建样本（仅NIfTI格式）"""
#     save_dir = os.path.join(args.output_dir, 'reconstructions', f'epoch_{epoch:04d}')
#     os.makedirs(save_dir, exist_ok=True)
    
#     for i in range(images.shape[0]):
#         # 获取样本名称
#         sample_name = f'sample_{i:02d}'
#         if sample_paths and i < len(sample_paths):
#             base_name = os.path.basename(sample_paths[i]).split('.')[0]
#             patient_id = base_name.split('-')[0]
#             sample_name = f'{patient_id}_sample_{i:02d}'
        
#         original_3d = images[i].cpu().numpy()
#         recon_3d = reconstructions[i].detach().cpu().numpy()
        
#         # 只保存为NIfTI格式
#         save_as_nifti(original_3d, recon_3d, save_dir, sample_name)
    
#     print(f"Saved {images.shape[0]} NIfTI reconstructions for epoch {epoch}")


# if __name__ == '__main__':

#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataset_csv',    required=True, type=str)
#     parser.add_argument('--cache_dir',      required=False, default=None, type=str)
#     parser.add_argument('--output_dir',     required=True, type=str)
#     parser.add_argument('--aekl_ckpt',      default=None,  type=str)
#     parser.add_argument('--disc_ckpt',      default=None,  type=str)
#     parser.add_argument('--num_workers',    default=8,     type=int)
#     parser.add_argument('--n_epochs',       default=1,  type=int)
#     parser.add_argument('--max_batch_size', default=1,     type=int)
#     parser.add_argument('--batch_size',     default=16,    type=int)
#     parser.add_argument('--lr',             default=1e-4,  type=float)
#     parser.add_argument('--aug_p',          default=0.8,   type=float)
#     parser.add_argument('--save_interval',  default=5,     type=int, help='Save reconstructions every N epochs')
#     parser.add_argument('--num_samples',    default=1,   type=int, help='Number of fixed samples to track')
#     args = parser.parse_args()

#     # 创建输出目录
#     os.makedirs(args.output_dir, exist_ok=True)
#     os.makedirs(os.path.join(args.output_dir, 'reconstructions'), exist_ok=True)

#     transforms_fn = transforms.Compose([
#         transforms.CopyItemsD(keys={'image_path'}, names=['image']),
#         transforms.LoadImageD(image_only=True, keys=['image']),
#         transforms.EnsureChannelFirstD(keys=['image']), 
#         transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
#         transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
#         transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
#     ])

#     dataset_df = pd.read_csv(args.dataset_csv)
#     train_df = dataset_df[ dataset_df.split == 'train' ]
#     trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)

#     train_loader = DataLoader(dataset=trainset, 
#                               num_workers=args.num_workers, 
#                               batch_size=args.max_batch_size, 
#                               shuffle=True, 
#                               persistent_workers=True, 
#                               pin_memory=True)

#     autoencoder   = init_autoencoder(args.aekl_ckpt).to(DEVICE)
#     discriminator = init_patch_discriminator(args.disc_ckpt).to(DEVICE)

#     adv_weight          = 0.025
#     perceptual_weight   = 0.001
#     kl_weight           = 1e-7

#     l1_loss_fn = L1Loss()
#     kl_loss_fn = KLDivergenceLoss()
#     adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore")
#         perc_loss_fn = PerceptualLoss(spatial_dims=3, 
#                                       network_type="squeeze", 
#                                       is_fake_3d=True, 
#                                       fake_3d_ratio=0.2).to(DEVICE)
    
#     optimizer_g = torch.optim.Adam(autoencoder.parameters(), lr=args.lr)
#     optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)

#     gradacc_g = GradientAccumulation(actual_batch_size=args.max_batch_size,
#                                      expect_batch_size=args.batch_size,
#                                      loader_len=len(train_loader),
#                                      optimizer=optimizer_g, 
#                                      grad_scaler=GradScaler())

#     gradacc_d = GradientAccumulation(actual_batch_size=args.max_batch_size,
#                                      expect_batch_size=args.batch_size,
#                                      loader_len=len(train_loader),
#                                      optimizer=optimizer_d, 
#                                      grad_scaler=GradScaler())

#     avgloss = utils.AverageLoss()
#     writer = SummaryWriter()
#     total_counter = 0

#     # 选择固定样本用于跟踪
#     print(f"Selecting {args.num_samples} fixed samples based on patient IDs...")
#     selected_sample_info = select_fixed_samples_by_patient(trainset, args.num_samples)

#     # 获取固定样本数据
#     fixed_indices = [info['index'] for info in selected_sample_info]
#     fixed_paths = [info['path'] for info in selected_sample_info]
#     fixed_patient_ids = [info['patient_id'] for info in selected_sample_info]

#     fixed_samples_list = []
#     for idx in fixed_indices:
#         sample = trainset[idx]
#         fixed_samples_list.append(sample['image'])

#     fixed_samples = torch.stack(fixed_samples_list).to(DEVICE)
#     fixed_samples_paths = fixed_paths

#     print(f"Selected {len(fixed_samples)} samples from {len(set(fixed_patient_ids))} unique patients")

#     for epoch in range(args.n_epochs):
        
#         autoencoder.train()
#         progress_bar = tqdm(enumerate(train_loader), total=len(train_loader))
#         progress_bar.set_description(f'Epoch {epoch}')

#         for step, batch in progress_bar:

#             with autocast(enabled=True):

#                 images = batch["image"].to(DEVICE)
#                 reconstruction, z_mu, z_sigma = autoencoder(images)

#                 logits_fake = discriminator(reconstruction.contiguous().float())[-1]

#                 rec_loss = l1_loss_fn(reconstruction.float(), images.float())
#                 kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)
#                 per_loss = perceptual_weight * perc_loss_fn(reconstruction.float(), images.float())
#                 gen_loss = adv_weight * adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)
                
#                 loss_g = rec_loss + kld_loss + per_loss + gen_loss
                
#             gradacc_g.step(loss_g, step)

#             with autocast(enabled=True):

#                 logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
#                 d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
#                 logits_real = discriminator(images.contiguous().detach())[-1]
#                 d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
#                 discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
#                 loss_d = adv_weight * discriminator_loss

#             gradacc_d.step(loss_d, step)

#             # Logging
#             avgloss.put('Generator/reconstruction_loss',    rec_loss.item())
#             avgloss.put('Generator/perceptual_loss',        per_loss.item())
#             avgloss.put('Generator/adverarial_loss',        gen_loss.item())
#             avgloss.put('Generator/kl_regularization',      kld_loss.item())
#             avgloss.put('Discriminator/adverarial_loss',    loss_d.item())

#             if total_counter % 10 == 0:
#                 step = total_counter // 10
#                 avgloss.to_tensorboard(writer, step)
#                 utils.tb_display_reconstruction(writer, step, images[0].detach().cpu(), reconstruction[0].detach().cpu())
        
#             total_counter += 1

#         # 定期保存重建结果（仅NIfTI格式）
#         if epoch % args.save_interval == 0 or epoch == args.n_epochs - 1:
#             autoencoder.eval()
            
#             with torch.no_grad():
#                 fixed_reconstruction, _, _ = autoencoder(fixed_samples)
#                 save_3d_reconstruction_samples(fixed_samples, fixed_reconstruction, epoch, fixed_samples_paths)
            
#             autoencoder.train()

#         # Save model checkpoints
#         torch.save(discriminator.state_dict(), os.path.join(args.output_dir, f'discriminator-ep-{epoch}.pth'))
#         torch.save(autoencoder.state_dict(),   os.path.join(args.output_dir, f'autoencoder-ep-{epoch}.pth'))

#     print("\nTraining completed!")
#     print(f"Reconstruction NIfTI files saved to: {os.path.join(args.output_dir, 'reconstructions')}")
import os
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from monai import transforms
from monai.utils import set_determinism
import nibabel as nib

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


set_determinism(0)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🔧 Using device: {DEVICE}")


def save_as_nifti(original_3d, recon_3d, save_dir, sample_name):
    """保存为NIfTI格式"""
    if len(original_3d.shape) == 4:  # (C, H, W, D)
        original = original_3d[0]
        recon = recon_3d[0]
    else:
        original = original_3d
        recon = recon_3d
    
    # NIfTI使用(X, Y, Z)顺序，需要转置
    original_nii = nib.Nifti1Image(original.transpose(2, 1, 0), np.eye(4))
    recon_nii = nib.Nifti1Image(recon.transpose(2, 1, 0), np.eye(4))
    
    # 保存压缩格式
    nib.save(original_nii, os.path.join(save_dir, f'{sample_name}_original.nii.gz'))
    nib.save(recon_nii, os.path.join(save_dir, f'{sample_name}_reconstruction.nii.gz'))
    print(f"  ✅ Saved: {sample_name}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv',    required=True, type=str)
    parser.add_argument('--cache_dir',      required=False, default=None, type=str)
    parser.add_argument('--output_dir',     required=True, type=str)
    parser.add_argument('--aekl_ckpt',      default=None,  type=str)
    parser.add_argument('--disc_ckpt',      default=None,  type=str)
    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    save_dir = os.path.join(args.output_dir, 'test_reconstruction')
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"🧪 MINIMAL TEST MODE")
    print(f"  Device: {DEVICE}")
    print(f"  Epochs: 1")
    print(f"  Samples: 1")
    print(f"  Output: {save_dir}")
    print(f"{'='*60}\n")

    # 数据加载
    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys={'image_path'}, names=['image']),
        transforms.LoadImageD(image_only=True, keys=['image']),
        transforms.EnsureChannelFirstD(keys=['image']), 
        transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
        transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
        transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
    ])

    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[dataset_df.split == 'train'].head(1)  # 只取1个样本
    print(f"📊 Loaded {len(train_df)} sample for testing")
    
    trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)

    train_loader = DataLoader(
        dataset=trainset, 
        num_workers=0, 
        batch_size=1, 
        shuffle=False,
        pin_memory=False
    )

    # 模型初始化
    print("🔨 Initializing models...")
    autoencoder   = init_autoencoder(args.aekl_ckpt).to(DEVICE)
    discriminator = init_patch_discriminator(args.disc_ckpt).to(DEVICE)

    # 损失函数
    adv_weight = 0.025
    perceptual_weight = 0.001
    kl_weight = 1e-7

    l1_loss_fn = L1Loss()
    kl_loss_fn = KLDivergenceLoss()
    adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perc_loss_fn = PerceptualLoss(
            spatial_dims=3, 
            network_type="squeeze", 
            is_fake_3d=True, 
            fake_3d_ratio=0.2
        ).to(DEVICE)
    
    optimizer_g = torch.optim.Adam(autoencoder.parameters(), lr=1e-4)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4)

    device_type = 'cuda' if DEVICE == 'cuda' else 'cpu'
    gradacc_g = GradientAccumulation(
        actual_batch_size=1,
        expect_batch_size=1,
        loader_len=len(train_loader),
        optimizer=optimizer_g, 
        grad_scaler=GradScaler(device_type)
    )

    gradacc_d = GradientAccumulation(
        actual_batch_size=1,
        expect_batch_size=1,
        loader_len=len(train_loader),
        optimizer=optimizer_d, 
        grad_scaler=GradScaler(device_type)
    )

    print("🚀 Starting test training...\n")

    # 只训练1个epoch
    epoch = 0
    autoencoder.train()
    
    for step, batch in enumerate(train_loader):
        print(f"📥 Processing batch {step+1}/{len(train_loader)}...")

        # Generator训练
        with autocast(device_type=device_type, enabled=True):
            images = batch["image"].to(DEVICE)
            print(f"  Image shape: {images.shape}")
            
            reconstruction, z_mu, z_sigma = autoencoder(images)
            print(f"  Reconstruction shape: {reconstruction.shape}")

            logits_fake = discriminator(reconstruction.contiguous().float())[-1]

            rec_loss = l1_loss_fn(reconstruction.float(), images.float())
            kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)
            per_loss = perceptual_weight * perc_loss_fn(reconstruction.float(), images.float())
            gen_loss = adv_weight * adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)
            
            loss_g = rec_loss + kld_loss + per_loss + gen_loss
            
        gradacc_g.step(loss_g, step)

        # Discriminator训练
        with autocast(device_type=device_type, enabled=True):
            logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
            d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
            logits_real = discriminator(images.contiguous().detach())[-1]
            d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
            discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
            loss_d = adv_weight * discriminator_loss

        gradacc_d.step(loss_d, step)

        print(f"  📉 Losses - Rec: {rec_loss.item():.6f}, KL: {kld_loss.item():.6f}, "
              f"Perc: {per_loss.item():.6f}, Gen: {gen_loss.item():.6f}, Disc: {loss_d.item():.6f}")

    # 保存重建结果
    print(f"\n💾 Saving reconstruction...")
    autoencoder.eval()
    
    with torch.no_grad():
        # 重新加载第一个样本
        sample = trainset[0]
        test_image = sample['image'].unsqueeze(0).to(DEVICE)
        test_path = sample.get('image_path', 'test_sample')
        
        reconstruction, _, _ = autoencoder(test_image)
        
        # 获取文件名
        if isinstance(test_path, str):
            base_name = os.path.basename(test_path).replace('.nii.gz', '').replace('.nii', '')
        else:
            base_name = 'test_sample'
        
        # 保存NIfTI
        original_np = test_image[0].cpu().numpy()
        recon_np = reconstruction[0].cpu().numpy()
        
        save_as_nifti(original_np, recon_np, save_dir, base_name)

    # 保存模型
    torch.save(autoencoder.state_dict(), os.path.join(args.output_dir, 'autoencoder_test.pth'))
    torch.save(discriminator.state_dict(), os.path.join(args.output_dir, 'discriminator_test.pth'))

    print(f"\n{'='*60}")
    print("✅ TEST COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"📁 Reconstructions saved to: {save_dir}")
    print(f"💾 Model checkpoints saved to: {args.output_dir}")
    print(f"\n📝 Files generated:")
    print(f"  - {base_name}_original.nii.gz")
    print(f"  - {base_name}_reconstruction.nii.gz")
    print(f"  - autoencoder_test.pth")
    print(f"  - discriminator_test.pth")
    print(f"{'='*60}\n")