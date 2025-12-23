# import os
# import random
# import csv
# import nibabel as nib
# import numpy as np
# from pathlib import Path
# from sklearn.model_selection import train_test_split

# # ==== 参数 ====
# input_dir = Path("/BrLP/ICH-pred/ICH-data/brain_image_before_preprocess")  # 原始数据目录
# output_dir = Path("/BrLP/ICH-pred/ICH-data/brain_image_preprocessed")
# imagesTr_dir = output_dir / "imagesTr"
# labelsTr_dir = output_dir / "labelsTr"
# csv_path = output_dir / "name_mapping.csv"

# window_width = 250
# window_level = 65

# # ==== 创建输出目录 ====
# imagesTr_dir.mkdir(parents=True, exist_ok=True)
# labelsTr_dir.mkdir(parents=True, exist_ok=True)

# # ==== 匹配文件 ====
# raw_images = sorted([f for f in input_dir.glob("*.nii.gz") if "_brain" not in f.name and "_ih" not in f.name])
# name_mapping = []

# # ==== 应用窗宽窗位 ====
# def apply_window(image_data, width, level):
#     lower = level - width / 2
#     upper = level + width / 2
#     image_data = np.clip(image_data, lower, upper)
#     image_data = (image_data - lower) / (upper - lower) * 255
#     return image_data.astype(np.uint8)

# # ==== 数据处理 ====
# for idx, raw_path in enumerate(raw_images, start=1):
#     if raw_path.name.endswith('.nii.gz'):
#         base_name = raw_path.name[:-7]
#     brain_path = raw_path.with_name(base_name + "_brain.nii.gz")
#     ih_path = raw_path.with_name(base_name + "_ih.nii.gz")

#     if not brain_path.exists() or not ih_path.exists():
#         print(f"缺少对应的 mask 文件: {raw_path.stem}")
#         break
#         # continue

#     # 读取数据
#     raw_img = nib.load(str(raw_path))
#     brain_mask = nib.load(str(brain_path))
#     ih_mask = nib.load(str(ih_path))

#     raw_data = raw_img.get_fdata()
#     brain_data = brain_mask.get_fdata()
#     ih_data = ih_mask.get_fdata()

#     # 应用脑部 mask
#     masked_data = raw_data * (brain_data > 0)

#     # 应用窗宽窗位
#     masked_data = apply_window(masked_data, window_width, window_level)

#     # 保存处理后的原始图像
#     new_name = f"CT_{idx:03d}_0000.nii.gz"
#     nib.save(nib.Nifti1Image(masked_data, raw_img.affine, raw_img.header), str(imagesTr_dir / new_name))

#     # 保存目标 mask
#     nib.save(nib.Nifti1Image(ih_data, ih_mask.affine, ih_mask.header), str(labelsTr_dir / f"CT_{idx:03d}.nii.gz"))

#     # 保存映射
#     name_mapping.append([raw_path.name, f"CT_{idx:03d}"])

# # ==== 保存 CSV ====
# with open(csv_path, "w", newline="") as f:
#     writer = csv.writer(f)
#     writer.writerow(["original_name", "new_id"])
#     writer.writerows(name_mapping)

# # ==== 划分训练/测试集 ====
# all_ids = [f"CT_{i:03d}" for i in range(1, len(name_mapping) + 1)]
# train_ids, test_ids = train_test_split(all_ids, test_size=0.2, random_state=42)

# with open(output_dir / "train_list.txt", "w") as f:
#     f.write("\n".join(train_ids))

# with open(output_dir / "test_list.txt", "w") as f:
#     f.write("\n".join(test_ids))

# print("✅ 处理完成！")
import os
import random
import csv
import nibabel as nib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

print("Starting data preprocessing...")

# ==== 参数 ====
input_dir = Path("~/Desktop/CT_merged")  # 原始数据目录
output_dir = Path("~/Desktop/CT_preprocessed")
imagesTr_dir = output_dir / "imagesTr"
# labelsTr_dir = output_dir / "labelsTr"
csv_path = output_dir / "name_mapping.csv"

window_width = 250
window_level = 65

print(f"Input directory: {input_dir}")
print(f"Output directory: {output_dir}")

# ==== 创建输出目录 ====
imagesTr_dir.mkdir(parents=True, exist_ok=True)
# labelsTr_dir.mkdir(parents=True, exist_ok=True)
print("Output directories created successfully.")

# ==== 匹配文件 ====
raw_images = sorted([f for f in input_dir.glob("*.nii.gz") if "_brain" not in f.name and "_ih" not in f.name])
print(f"Found {len(raw_images)} raw image files to process.")
name_mapping = []

# ==== 应用窗宽窗位 ====
def apply_window(image_data, width, level):
    lower = level - width / 2
    upper = level + width / 2
    image_data = np.clip(image_data, lower, upper)
    image_data = (image_data - lower) / (upper - lower) * 255
    return image_data.astype(np.uint8)

# ==== 数据处理 ====
for idx, raw_path in enumerate(raw_images, start=1):
    print(f"Processing file {idx}/{len(raw_images)}: {raw_path.name}")
    
    if raw_path.name.endswith('.nii.gz'):
        base_name = raw_path.name[:-7]
    # brain_path = raw_path.with_name(base_name + "_brain.nii.gz")
    # ih_path = raw_path.with_name(base_name + "_ih.nii.gz")

    # if not brain_path.exists() or not ih_path.exists():
        # print(f"Missing corresponding mask files for: {raw_path.stem}")
        # break
        # continue

    print(f"  Loading images...")
    # 读取数据
    raw_img = nib.load(str(raw_path))
    # brain_mask = nib.load(str(brain_path))
    # ih_mask = nib.load(str(ih_path))

    raw_data = raw_img.get_fdata()
    # brain_data = brain_mask.get_fdata()
    # ih_data = ih_mask.get_fdata()

    print(f"  Applying brain mask and windowing...")
    # 应用脑部 mask
    # masked_data = raw_data * (brain_data > 0)
    masked_data = raw_data  # 假设不使用脑部mask

    # 应用窗宽窗位
    masked_data = apply_window(masked_data, window_width, window_level)

    print(f"  Saving processed images...")
    # 保存处理后的原始图像 (保留原名)
    processed_name = raw_path.name
    nib.save(nib.Nifti1Image(masked_data, raw_img.affine, raw_img.header), str(imagesTr_dir / processed_name))

    # 保存目标 mask (保留原名)
    # label_name = base_name + "_ih.nii.gz"
    # nib.save(nib.Nifti1Image(ih_data, ih_mask.affine, ih_mask.header), str(labelsTr_dir / label_name))

    # 保存映射 (现在原名和新名相同)
    name_mapping.append([raw_path.name, raw_path.name])
    
    print(f"  Completed processing: {raw_path.name}")

print("Saving name mapping CSV...")
# ==== 保存 CSV ====
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["original_name", "new_id"])
    writer.writerows(name_mapping)

print("Creating train/test split...")
# ==== 划分训练/测试集 ====
all_ids = [mapping[1] for mapping in name_mapping]  # 使用保留的原始文件名
train_ids, test_ids = train_test_split(all_ids, test_size=0.2, random_state=42)

with open(output_dir / "train_list.txt", "w") as f:
    f.write("\n".join(train_ids))

with open(output_dir / "test_list.txt", "w") as f:
    f.write("\n".join(test_ids))

print(f"Train/test split completed. Train: {len(train_ids)}, Test: {len(test_ids)}")
print("✅ Processing completed successfully!")