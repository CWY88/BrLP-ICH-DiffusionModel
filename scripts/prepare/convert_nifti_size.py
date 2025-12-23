import os
import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
from monai.transforms import SpacingD, ResizeWithPadOrCropD
from monai.data import MetaTensor

def find_nii_files(root_dir):
    """递归查找所有.nii.gz文件（排除mask文件）"""
    nii_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            # 排除包含_ih的mask文件，避免重复处理
            if f.endswith('.nii.gz') and '_ih' not in f:
                nii_files.append(os.path.join(dirpath, f))
    return nii_files

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)

def mask_file_from_image_file(image_file):
    """根据图像文件名生成对应的mask文件名"""
    if image_file.endswith('.nii.gz'):
        mask_file = image_file.replace('.nii.gz', '_ih.nii.gz')
    elif image_file.endswith('.nii'):
        mask_file = image_file.replace('.nii', '_ih.nii')
    else:
        raise ValueError(f"Unexpected file extension: {image_file}")
    return mask_file

def convert_nifti_and_mask(
    in_file, mask_file, out_file, out_mask_file,
    target_spacing=(1.5, 1.5, 1.5), target_shape=(160, 160, 96)
):
    """处理单个图像和mask文件"""
    # 加载图像
    img = nib.load(in_file)
    data = img.get_fdata(dtype=np.float32)
    if data.ndim == 3:
        data = np.expand_dims(data, axis=0)
    meta_img = MetaTensor(torch.tensor(data, dtype=torch.float32), affine=img.affine)

    # 加载mask
    mask = nib.load(mask_file)
    mask_data = mask.get_fdata(dtype=np.float32)
    if mask_data.ndim == 3:
        mask_data = np.expand_dims(mask_data, axis=0)
    meta_mask = MetaTensor(torch.tensor(mask_data, dtype=torch.float32), affine=mask.affine)

    # 重采样到目标spacing
    spacingd = SpacingD(
        keys=["image", "mask"],
        pixdim=target_spacing,
        mode=("bilinear", "nearest"),
        align_corners=False
    )
    input_dict = {"image": meta_img, "mask": meta_mask}
    out_dict = spacingd(input_dict)
    img_sp = out_dict["image"]
    mask_sp = out_dict["mask"]

    # 调整到目标shape
    resized = ResizeWithPadOrCropD(
        keys=["image", "mask"],
        spatial_size=target_shape
    )
    out_dict = resized({"image": img_sp, "mask": mask_sp})
    img_rs = out_dict["image"]
    mask_rs = out_dict["mask"]

    # 转换回numpy并保存（使用变换后的affine矩阵）
    img_np = img_rs.squeeze(0).cpu().numpy()
    mask_np = mask_rs.squeeze(0).cpu().numpy()
    img_affine = img_rs.affine.cpu().numpy()
    mask_affine = mask_rs.affine.cpu().numpy()
    
    nib.save(nib.Nifti1Image(img_np, img_affine), out_file)
    nib.save(nib.Nifti1Image(mask_np, mask_affine), out_mask_file)

def main(
    input_root,
    mask_root,
    output_root,
    output_mask_root,
    target_spacing=(1.5, 1.5, 1.5),
    target_shape=(160, 160, 96)
):
    """主函数：批量处理所有NIfTI文件"""
    # 查找所有需要处理的文件
    nii_files = find_nii_files(input_root)
    print(f"Found {len(nii_files)} NIfTI files to process")
    
    # 逐个处理
    for in_file in tqdm(nii_files, desc="Converting NIfTI files and masks"):
        # 计算相对路径
        rel_path = os.path.relpath(in_file, input_root)
        
        # 构造mask文件路径
        mask_rel_path = mask_file_from_image_file(rel_path)
        mask_file = os.path.join(mask_root, mask_rel_path)
        
        # 构造输出文件路径
        out_file = os.path.join(output_root, rel_path)
        out_mask_file = os.path.join(output_mask_root, mask_rel_path)
        
        # 确保输出目录存在
        ensure_dir(os.path.dirname(out_file))
        ensure_dir(os.path.dirname(out_mask_file))
        
        # 检查mask文件是否存在
        if not os.path.exists(mask_file):
            print(f"\nWarning: Mask file not found for: {in_file}")
            print(f"Expected mask at: {mask_file}")
            continue
        
        try:
            # 执行转换
            convert_nifti_and_mask(
                in_file, mask_file, out_file, out_mask_file,
                target_spacing=target_spacing, target_shape=target_shape
            )
        except Exception as e:
            print(f"\nError processing {in_file}: {str(e)}")
            continue
    
    print("\nProcessing complete!")

if __name__ == "__main__":
    # 设置输入输出路径
    input_root = "/data/ICH_Diffusion/ICH_data/brain_image"
    mask_root = "/data/ICH_Diffusion/ICH_data/seg_ih"
    output_root = "/data/ICH_Diffusion/ICH_data/brain_image_resized"
    output_mask_root = "/data/ICH_Diffusion/ICH_data/seg_ih_resized"
    
    # 设置处理参数
    target_spacing = (1.5, 1.5, 1.5)  # 目标体素spacing (mm)
    target_shape = (160, 160, 96)      # 目标图像尺寸
    
    # 执行处理
    main(input_root, mask_root, output_root, output_mask_root, 
         target_spacing, target_shape)
# import os
# import nibabel as nib
# import numpy as np
# import torch
# from tqdm import tqdm
# from monai.transforms import SpacingD, ResizeWithPadOrCropD
# from monai.data import MetaTensor

# def find_nii_files(root_dir):
#     nii_files = []
#     for dirpath, _, filenames in os.walk(root_dir):
#         for f in filenames:
#             # exclude mask files with _ih to avoid double-processing
#             if f.endswith('.nii.gz') and '_ih' not in f:
#                 nii_files.append(os.path.join(dirpath, f))
#     return nii_files

# def ensure_dir(path):
#     if not os.path.exists(path):
#         os.makedirs(path)

# def mask_file_from_image_file(image_file):
#     # Insert _ih before .nii.gz
#     base, ext = os.path.splitext(image_file)
#     if ext == ".gz":  # .nii.gz
#         base, _ = os.path.splitext(base)
#         mask_file = base + "_ih.nii.gz"
#     else:
#         mask_file = base + "_ih.nii"
#     return mask_file

# def convert_nifti_and_mask(
#     in_file, mask_file, out_file, out_mask_file,
#     target_spacing=(1.5, 1.5, 1.5), target_shape=(160, 160, 96)
# ):
#     # Image
#     img = nib.load(in_file)
#     affine = img.affine
#     data = img.get_fdata()
#     if data.ndim == 3:
#         data = np.expand_dims(data, axis=0)
#     meta_img = MetaTensor(torch.tensor(data, dtype=torch.float32), affine=affine)

#     # Mask
#     mask = nib.load(mask_file)
#     mask_data = mask.get_fdata()
#     if mask_data.ndim == 3:
#         mask_data = np.expand_dims(mask_data, axis=0)
#     meta_mask = MetaTensor(torch.tensor(mask_data, dtype=torch.float32), affine=mask.affine)

#     # Spacing
#     spacingd = SpacingD(
#         keys=["image", "mask"],
#         pixdim=target_spacing,
#         mode=("bilinear", "nearest"),
#         align_corners=False,
#         dtype=np.float32,
#     )
#     input_dict = {"image": meta_img, "mask": meta_mask}
#     out_dict = spacingd(input_dict)
#     img_sp = out_dict["image"]
#     mask_sp = out_dict["mask"]

#     # Resize
#     resized = ResizeWithPadOrCropD(
#         keys=["image", "mask"],
#         spatial_size=target_shape
#     )
#     out_dict = resized({"image": img_sp, "mask": mask_sp})
#     img_rs = out_dict["image"]
#     mask_rs = out_dict["mask"]

#     # Remove channel dim, convert back to numpy
#     img_np = img_rs.squeeze(0).cpu().numpy()
#     mask_np = mask_rs.squeeze(0).cpu().numpy()
#     nib.save(nib.Nifti1Image(img_np, affine), out_file)
#     nib.save(nib.Nifti1Image(mask_np, affine), out_mask_file)

# def main(
#     input_root,
#     mask_root,
#     output_root,
#     output_mask_root,
#     target_spacing=(1.5, 1.5, 1.5),
#     target_shape=(160, 160, 96)
# ):
#     nii_files = find_nii_files(input_root)
#     for in_file in tqdm(nii_files, desc="Converting NIfTI files and masks"):
#         rel_path = os.path.relpath(in_file, input_root)
#         # Construct mask file path using the naming convention
#         mask_rel_path = mask_file_from_image_file(rel_path)
#         mask_file = os.path.join(mask_root, mask_rel_path)
#         out_file = os.path.join(output_root, rel_path)
#         out_mask_file = os.path.join(output_mask_root, mask_rel_path)
#         ensure_dir(os.path.dirname(out_file))
#         ensure_dir(os.path.dirname(out_mask_file))
#         if not os.path.exists(mask_file):
#             print(f"Mask file not found for: {in_file}")
#             continue
#         convert_nifti_and_mask(
#             in_file, mask_file, out_file, out_mask_file,
#             target_spacing=target_spacing, target_shape=target_shape
#         )

# if __name__ == "__main__":
#     # Set your paths here
#     input_root = "/data/ICH_Diffusion/ICH_data/brain_image"
#     mask_root = "/data/ICH_Diffusion/ICH_data/seg_ih"
#     output_root = "/data/ICH_Diffusion/ICH_data/brain_image_resized"
#     output_mask_root = "/data/ICH_Diffusion/ICH_data/seg_ih_resized"
#     target_spacing = (1.5, 1.5, 1.5)
#     target_shape = (160, 160, 96)

#     main(input_root, mask_root, output_root, output_mask_root, target_spacing, target_shape)