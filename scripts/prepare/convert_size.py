import os
import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
from monai.transforms import Spacing
from monai.transforms import ResizeWithPadOrCrop
from monai.data import MetaTensor

def find_nii_files(root_dir):
    """递归查找所有.nii.gz文件"""
    nii_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith('.nii.gz'):
                nii_files.append(os.path.join(dirpath, f))
    return nii_files

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)

def convert_nifti(
    in_file, out_file,
    target_spacing=(1.5, 1.5, 1.5), target_shape=(160, 160, 96)
):
    """处理单个图像文件"""
    # 加载图像
    img = nib.load(in_file)
    data = img.get_fdata(dtype=np.float32)
    if data.ndim == 3:
        data = np.expand_dims(data, axis=0)
    meta_img = MetaTensor(torch.tensor(data, dtype=torch.float32), affine=img.affine)

    # 重采样到目标spacing
    spacing = Spacing(
        pixdim=target_spacing,
        mode="bilinear",
        align_corners=False
    )
    img_sp = spacing(meta_img)

    # 调整到目标shape
    resize = ResizeWithPadOrCrop(spatial_size=target_shape)
    img_rs = resize(img_sp)

    # 转换回numpy并保存（使用变换后的affine矩阵）
    img_np = img_rs.squeeze(0).cpu().numpy()
    img_affine = img_rs.affine.cpu().numpy()
    
    nib.save(nib.Nifti1Image(img_np, img_affine), out_file)

def main(
    input_root,
    output_root,
    target_spacing=(1.5, 1.5, 1.5),
    target_shape=(160, 160, 96)
):
    """主函数：批量处理所有NIfTI文件"""
    # 查找所有需要处理的文件
    nii_files = find_nii_files(input_root)
    print(f"Found {len(nii_files)} NIfTI files to process")
    
    # 逐个处理
    for in_file in tqdm(nii_files, desc="Converting NIfTI files"):
        # 计算相对路径
        rel_path = os.path.relpath(in_file, input_root)
        
        # 构造输出文件路径
        out_file = os.path.join(output_root, rel_path)
        
        # 确保输出目录存在
        ensure_dir(os.path.dirname(out_file))
        
        try:
            # 执行转换
            convert_nifti(
                in_file, out_file,
                target_spacing=target_spacing, target_shape=target_shape
            )
        except Exception as e:
            print(f"\nError processing {in_file}: {str(e)}")
            continue
    
    print("\nProcessing complete!")

if __name__ == "__main__":
    # 设置输入输出路径
    input_root = "/data/ICH_Diffusion/ICH_data/brain_image"
    output_root = "/data/ICH_Diffusion/ICH_data/brain_image_resized"
    
    # 设置处理参数
    target_spacing = (1.5, 1.5, 1.5)  # 目标体素spacing (mm)
    target_shape = (160, 160, 96)      # 目标图像尺寸
    
    # 执行处理
    main(input_root, output_root, target_spacing, target_shape)