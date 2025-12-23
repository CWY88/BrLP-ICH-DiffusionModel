import pandas as pd
import os
from tqdm import tqdm

def check_images_exist():
    # --- 配置区域 ---
    csv_filename = 'rsna_IH6000_ae_training.csv'  # CSV 文件名
    column_name = 'image_path'                     # 需要检查的列名
    output_filename = 'output.txt'                 # 输出结果的文件名
    
    # 如果 CSV 中的路径是相对路径（例如 train/images/xxx.png），
    # 而你运行脚本的位置不在根目录，请在这里填入前缀路径。
    # 如果 CSV 里已经是绝对路径，或者相对路径是正确的，保持为空字符串 '' 即可。
    root_dir_prefix = '' 
    # 示例: root_dir_prefix = '/home/data/rsna/'
    # ----------------

    # 1. 读取 CSV 文件
    if not os.path.exists(csv_filename):
        print(f"❌ 错误: 找不到文件 {csv_filename}")
        return

    print(f"正在读取 {csv_filename} ...")
    try:
        df = pd.read_csv(csv_filename)
    except Exception as e:
        print(f"❌ 读取 CSV 失败: {e}")
        return

    if column_name not in df.columns:
        print(f"❌ 错误: CSV 文件中找不到列名 '{column_name}'")
        print(f"现有列名: {list(df.columns)}")
        return

    # 2. 准备检查
    total_files = len(df)
    missing_files = []
    
    print(f"开始检查 {total_files} 个文件路径...")

    # 3. 遍历检查
    # 使用 tqdm 显示进度条，desc 是进度条左边的文字
    for path in tqdm(df[column_name], desc="Checking"):
        # 处理可能的空值或非字符串格式
        if pd.isna(path):
            continue
            
        path_str = str(path).strip() # 去除首尾空格
        
        # 拼接完整路径
        full_path = os.path.join(root_dir_prefix, path_str)
        
        # 核心检查逻辑
        if not os.path.exists(full_path):
            missing_files.append(full_path)

    # 4. 输出结果
    if len(missing_files) > 0:
        print(f"\n⚠️  发现 {len(missing_files)} 个文件缺失！")
        
        try:
            with open(output_filename, 'w', encoding='utf-8') as f:
                for item in missing_files:
                    f.write(f"{item}\n")
            print(f"✅ 缺失的文件列表已保存至当前目录下的: {output_filename}")
        except Exception as e:
            print(f"❌ 写入 {output_filename} 失败: {e}")
            
    else:
        print("\n🎉 完美！CSV 中的所有文件都真实存在。")

if __name__ == '__main__':
    check_images_exist()