# verify_shapes.py
import nibabel as nib
from pathlib import Path
from collections import Counter

def check_all_shapes(directory):
    """检查目录中所有 NIfTI 文件的形状"""
    path = Path(directory)
    nifti_files = list(path.rglob("*.nii.gz"))
    
    shapes = []
    problem_files = []
    
    for nifti_file in nifti_files:
        img = nib.load(nifti_file)
        shapes.append(img.shape)
        
        # 如果不是目标形状，记录下来
        if img.shape != (160, 160, 96):
            problem_files.append((nifti_file.name, img.shape))
    
    shape_counts = Counter(shapes)
    print(f"\nTotal files: {len(nifti_files)}")
    print("\nShape distribution:")
    for shape, count in shape_counts.items():
        print(f"  {shape}: {count} files")
    
    if problem_files:
        print(f"\n⚠️  Found {len(problem_files)} files with incorrect shape:")
        for filename, shape in problem_files[:10]:  # 只显示前10个
            print(f"  {filename}: {shape}")
        if len(problem_files) > 10:
            print(f"  ... and {len(problem_files) - 10} more")
    else:
        print("\n✓ All files have correct shape (160, 160, 96)")
    
    return shape_counts

if __name__ == "__main__":
    check_all_shapes("/home/sribd/Desktop/Haolin_Test_non_overlap_with_IH6000_bet_preprocessed/imagesTr_resized")