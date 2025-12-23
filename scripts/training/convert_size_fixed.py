import nibabel as nib
import numpy as np
from pathlib import Path
import shutil

def fix_nifti_orientation(input_path, output_path):
    """
    强制将 NIfTI 图像统一为 (160, 160, 96) 形状
    """
    # 读取图像
    img = nib.load(input_path)
    data = img.get_fdata()
    
    print(f"Original shape: {data.shape}")
    
    # 目标形状
    target_shape = (160, 160, 96)
    
    # 如果形状已经正确，直接返回
    if data.shape == target_shape:
        print("Shape already correct, copying file...")
        shutil.copy(input_path, output_path)
        return
    
    # 如果是 (96, 160, 160) - 需要转置为 (160, 160, 96)
    if data.shape == (96, 160, 160):
        print("Transposing from (96, 160, 160) to (160, 160, 96)...")
        data = np.transpose(data, (1, 2, 0))  # 将第一个维度移到最后
    
    # 如果是 (160, 96, 160) - 需要转置
    elif data.shape == (160, 96, 160):
        print("Transposing from (160, 96, 160) to (160, 160, 96)...")
        data = np.transpose(data, (0, 2, 1))  # 交换后两个维度
    
    # 如果还有其他形状，尝试 resize
    if data.shape != target_shape:
        print(f"Warning: Unexpected shape {data.shape}, attempting to resize...")
        from scipy.ndimage import zoom
        
        zoom_factors = [target_shape[i] / data.shape[i] for i in range(3)]
        data = zoom(data, zoom_factors, order=1)
    
    print(f"Final shape: {data.shape}")
    
    # 保存
    new_img = nib.Nifti1Image(data, img.affine, img.header)
    nib.save(new_img, output_path)

def process_directory(input_dir, output_dir):
    """
    处理整个目录
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 找到所有 .nii.gz 文件
    nifti_files = list(input_path.rglob("*.nii.gz"))
    print(f"Found {len(nifti_files)} NIfTI files")
    
    shape_before = {}
    shape_after = {}
    
    for i, nifti_file in enumerate(nifti_files):
        print(f"\n[{i+1}/{len(nifti_files)}] Processing: {nifti_file.name}")
        
        # 记录原始形状
        original_img = nib.load(str(nifti_file))
        original_shape = original_img.shape
        shape_before[original_shape] = shape_before.get(original_shape, 0) + 1
        
        # 保持相对路径结构
        relative_path = nifti_file.relative_to(input_path)
        output_file = output_path / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            fix_nifti_orientation(str(nifti_file), str(output_file))
            
            # 验证输出形状
            output_img = nib.load(str(output_file))
            output_shape = output_img.shape
            shape_after[output_shape] = shape_after.get(output_shape, 0) + 1
            
        except Exception as e:
            print(f"Error processing {nifti_file}: {e}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("\nShapes BEFORE processing:")
    for shape, count in sorted(shape_before.items()):
        print(f"  {shape}: {count} files")
    
    print("\nShapes AFTER processing:")
    for shape, count in sorted(shape_after.items()):
        print(f"  {shape}: {count} files")

if __name__ == "__main__":
    input_dir = "/home/srtbd/Desktop/Haolin_Test_non_overlap_with_IH6000_bet_preprocessed"
    output_dir = "/home/srtbd/Desktop/Haolin_Test_fixed_160_160_96"
    
    process_directory(input_dir, output_dir)