
# # ==== 应用窗宽窗位 ====
def apply_window(image_data, width, level):
    lower = level - width / 2
    upper = level + width / 2
    image_data = np.clip(image_data, lower, upper)
    image_data = (image_data - lower) / (upper - lower) * 255
    return image_data.astype(np.uint8)


#去除颅骨

import os
import SimpleITK as sitk


def get_brain_mask(image):
    arr = sitk.GetArrayFromImage(image)
    min_val, max_val = arr.min(), arr.max()

    print(f"Image intensity range: {min_val} ~ {max_val}")

    if min_val < 0 and max_val > 1000:  
        # HU 值
        print("-> HU detected, using fixed threshold [-100, 300]")
        mask = sitk.BinaryThreshold(image, lowerThreshold=-10, upperThreshold=300, insideValue=1, outsideValue=0)
    else:
        # 非 HU 值 (0-255 或 0-4095)
        print("-> Non-HU detected, using Otsu threshold")
        mask = sitk.OtsuThreshold(image, 0, 1)

    # 提取最大连通域
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    largest_label = max(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l))
    brain_mask = sitk.BinaryThreshold(cc, lowerThreshold=largest_label, upperThreshold=largest_label)

    # 形态学 refine: 腐蚀 -> 膨胀 (去掉外层残留)
    brain_mask = sitk.BinaryErode(brain_mask, (5, 5, 5))   # 先腐蚀
    brain_mask = sitk.BinaryDilate(brain_mask, (5, 5, 5))  # 再膨胀

    return brain_mask


def skull_strip_ct(input_path, output_path):
    image = sitk.ReadImage(input_path)
    brain_mask = get_brain_mask(image)
    brain_only = sitk.Mask(image, brain_mask)
    sitk.WriteImage(brain_only, output_path)


def process_folder(folder):
    for fname in os.listdir(folder):
        if fname.endswith(".nii.gz") and "_seg.nii.gz" not in fname and "_brain.nii.gz" not in fname and "_ih.nii.gz" not in fname:
            input_path = os.path.join(folder, fname)
            output_path = os.path.join(folder, fname.replace(".nii.gz", "_brain.nii.gz"))
            print(f"Processed: {fname} -> {os.path.basename(output_path)}")
            skull_strip_ct(input_path, output_path)
            # print(f"Processed: {fname} -> {os.path.basename(output_path)}")
            # break

if __name__ == "__main__":
    input_folder = "/nvme-data/ICH/dataset_2/Haolin_Test"  # TODO: 修改为你的NIfTI数据目录
    process_folder(input_folder)
