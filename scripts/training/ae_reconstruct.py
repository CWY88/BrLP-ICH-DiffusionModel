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

from torch.utils.data import DataLoader

from brlp import const
from brlp import (
    init_autoencoder,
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
    """选择来自不同患者的固定样本"""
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
    """使用参考图像的头文件信息保存NIfTI文件"""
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


def load_fixed_samples(dataset, indices):
    """从数据集中加载固定样本"""
    samples = []
    metas = []
    for idx in indices:
        sample = dataset[idx]
        samples.append(sample['image'])
        metas.append(sample['image'])
    return torch.stack(samples, dim=0).cpu(), metas


def generate_reconstructions_from_checkpoint(autoencoder, trainset, fixed_indices, 
                                            fixed_paths, checkpoint_path, output_dir, 
                                            device, mini_batch_size=4):
    """
    从checkpoint加载参数并生成重建图像
    
    Args:
        autoencoder: 初始化的autoencoder模型
        trainset: 数据集
        fixed_indices: 样本索引列表
        fixed_paths: 样本路径列表
        checkpoint_path: 模型参数文件路径
        output_dir: 输出目录
        device: 设备
        mini_batch_size: 批处理大小
    """
    # 加载模型参数
    print(f"\n{'='*60}")
    print(f"Loading checkpoint from: {checkpoint_path}")
    print(f"{'='*60}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    autoencoder.load_state_dict(torch.load(checkpoint_path, map_location=device))
    autoencoder.eval()
    print(f"✓ Checkpoint loaded successfully")
    
    # 提取epoch信息（如果文件名包含）
    basename = os.path.basename(checkpoint_path)
    if 'ep-' in basename:
        epoch_str = basename.split('ep-')[1].split('.')[0]
        save_dir = os.path.join(output_dir, 'reconstructions', f'epoch_{epoch_str}')
    else:
        save_dir = os.path.join(output_dir, 'reconstructions', 'inference')
    
    os.makedirs(save_dir, exist_ok=True)
    print(f"✓ Output directory: {save_dir}")
    
    total_saved = 0
    
    print(f"\n{'='*60}")
    print(f"Generating reconstructions for {len(fixed_indices)} samples...")
    print(f"{'='*60}\n")
    
    with torch.no_grad():
        # 分批处理
        for i in tqdm(range(0, len(fixed_indices), mini_batch_size), desc="Processing batches"):
            batch_indices = fixed_indices[i:i + mini_batch_size]
            batch_paths = fixed_paths[i:i + mini_batch_size] if fixed_paths else None
            
            # 加载当前批次
            batch_samples, batch_metas = load_fixed_samples(trainset, batch_indices)
            batch_samples = batch_samples.to(device)
            
            # 生成重建
            reconstructions, _, _ = autoencoder(batch_samples)
            
            # 立即移到CPU
            reconstructions = reconstructions.cpu().float()
            batch_samples = batch_samples.cpu().float()
            
            # 保存当前批次
            batch_size = reconstructions.shape[0]
            for j in range(batch_size):
                sample_idx = i + j
                sample_name = f'sample_{sample_idx:02d}'
                if batch_paths and j < len(batch_paths):
                    base_name = os.path.basename(batch_paths[j]).split('.')[0]
                    patient_id = base_name.split('-')[0]
                    sample_name = f'{patient_id}_sample_{sample_idx:02d}'
                
                reference_meta = batch_metas[j]
                
                # 保存原始图像
                save_nifti_with_header(
                    batch_samples[j],
                    os.path.join(save_dir, f'{sample_name}_original.nii.gz'),
                    reference_meta
                )
                
                # 保存重建图像
                save_nifti_with_header(
                    reconstructions[j],
                    os.path.join(save_dir, f'{sample_name}_reconstruction.nii.gz'),
                    reference_meta
                )
            
            total_saved += batch_size
            
            # 清理GPU内存
            del batch_samples, reconstructions
            torch.cuda.empty_cache()
    
    print(f"\n{'='*60}")
    print(f"✓ Successfully saved {total_saved} reconstruction pairs!")
    print(f"✓ Output directory: {save_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate reconstructions from trained autoencoder checkpoint')
    
    # 必需参数
    parser.add_argument('--dataset_csv', required=True, type=str,
                        help='Path to dataset CSV file')
    parser.add_argument('--checkpoint', required=True, type=str,
                        help='Path to autoencoder checkpoint (.pth file)')
    parser.add_argument('--output_dir', required=True, type=str,
                        help='Output directory for reconstructions')
    
    # 可选参数
    parser.add_argument('--cache_dir', default=None, type=str,
                        help='Cache directory for MONAI dataset')
    parser.add_argument('--num_workers', default=8, type=int,
                        help='Number of data loading workers')
    parser.add_argument('--num_samples', default=40, type=int,
                        help='Number of samples to reconstruct')
    parser.add_argument('--recon_batch_size', default=4, type=int,
                        help='Mini-batch size for reconstruction (to avoid OOM)')
    parser.add_argument('--split', default='train', type=str, choices=['train', 'val', 'test'],
                        help='Which split to use (train/val/test)')
    
    args = parser.parse_args()

    try:
        # 清理CUDA缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(0.9, device=1)

        # 创建输出目录
        os.makedirs(args.output_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print("RECONSTRUCTION GENERATION FROM CHECKPOINT")
        print("="*60)
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Dataset: {args.dataset_csv}")
        print(f"Output: {args.output_dir}")
        print(f"Split: {args.split}")
        print(f"Num samples: {args.num_samples}")
        print(f"Batch size: {args.recon_batch_size}")
        print("="*60 + "\n")

        # 定义transforms（与训练时保持一致）
        transforms_fn = transforms.Compose([
            transforms.CopyItemsD(keys={'image_path'}, names=['image']),
            transforms.LoadImageD(image_only=False, keys=['image']),
            transforms.EnsureChannelFirstD(keys=['image']),
            transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
            transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
            transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
        ])

        # 加载数据集
        print("Loading dataset...")
        dataset_df = pd.read_csv(args.dataset_csv)
        split_df = dataset_df[dataset_df.split == args.split]
        dataset = get_dataset_from_pd(split_df, transforms_fn, args.cache_dir)
        print(f"✓ Dataset loaded: {len(dataset)} samples from {args.split} split\n")

        # 初始化模型（不加载预训练参数）
        print("Initializing autoencoder...")
        autoencoder = init_autoencoder(ckpt_path=None).to(DEVICE)
        print(f"✓ Autoencoder initialized\n")

        # 选择固定样本
        print("Selecting fixed samples...")
        selected_sample_info = select_fixed_samples_by_patient(dataset, args.num_samples)
        fixed_indices = [info['index'] for info in selected_sample_info]
        fixed_paths = [info['path'] for info in selected_sample_info]
        print(f"\n✓ Selected {len(fixed_indices)} samples from unique patients\n")

        # 生成重建图像
        generate_reconstructions_from_checkpoint(
            autoencoder=autoencoder,
            trainset=dataset,
            fixed_indices=fixed_indices,
            fixed_paths=fixed_paths,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            device=DEVICE,
            mini_batch_size=args.recon_batch_size
        )

        print("\n" + "="*60)
        print("✓ Reconstruction generation completed successfully!")
        print("="*60)

    except Exception as e:
        print(f"\n{'='*60}")
        print(f"✗ Failed with error:")
        print(f"{'='*60}")
        print(f"{e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 最终清理
        if torch.cuda.is_available():
            torch.cuda.empty_cache()