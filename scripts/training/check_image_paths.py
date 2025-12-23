#!/usr/bin/env python3
"""
检查CSV文件中的image_path列，验证文件是否存在
不存在的路径会被输出到output.txt，并从CSV中删除对应的行
"""

import pandas as pd
import os
from pathlib import Path

def check_and_clean_csv(csv_path, output_txt='output.txt'):
    """
    检查CSV文件中的image_path，删除不存在的文件对应的行
    
    参数:
        csv_path: CSV文件路径
        output_txt: 输出不存在文件路径的文本文件
    """
    print(f"正在读取CSV文件: {csv_path}")
    
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 检查是否有image_path列
    if 'image_path' not in df.columns:
        print(f"错误: CSV文件中没有找到'image_path'列")
        print(f"可用的列: {df.columns.tolist()}")
        return
    
    print(f"原始数据行数: {len(df)}")
    
    # 检查每个image_path是否存在
    missing_paths = []
    valid_indices = []
    
    for idx, row in df.iterrows():
        image_path = row['image_path']
        
        # 检查文件是否存在
        if pd.notna(image_path) and os.path.exists(image_path):
            valid_indices.append(idx)
        else:
            missing_paths.append(image_path if pd.notna(image_path) else "NaN")
            print(f"不存在: {image_path}")
    
    # 输出不存在的路径到output.txt
    if missing_paths:
        with open(output_txt, 'w') as f:
            f.write("以下image_path对应的文件不存在:\n")
            f.write("-" * 50 + "\n")
            for path in missing_paths:
                f.write(f"{path}\n")
        print(f"\n已将{len(missing_paths)}个不存在的路径写入到 {output_txt}")
    else:
        print("\n所有image_path都存在！")
    
    # 创建只包含有效路径的新DataFrame
    df_cleaned = df.loc[valid_indices].copy()
    
    print(f"清理后数据行数: {len(df_cleaned)}")
    print(f"删除了 {len(df) - len(df_cleaned)} 行")
    
    # 保存清理后的CSV（覆盖原文件）
    # 如果你想保留原文件，可以改成其他文件名
    output_csv = csv_path  # 覆盖原文件
    # output_csv = csv_path.replace('.csv', '_cleaned.csv')  # 或保存为新文件
    
    df_cleaned.to_csv(output_csv, index=False)
    print(f"\n清理后的CSV已保存到: {output_csv}")
    
    return df_cleaned, missing_paths


if __name__ == "__main__":
    import sys
    
    # 默认CSV文件名
    csv_file = "rsna_IH6000_ae_training.csv"
    
    # 如果命令行提供了参数，使用提供的文件名
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    
    # 检查CSV文件是否存在
    if not os.path.exists(csv_file):
        print(f"错误: CSV文件不存在: {csv_file}")
        print(f"用法: python {sys.argv[0]} [csv_file_path]")
        sys.exit(1)
    
    # 执行检查和清理
    try:
        check_and_clean_csv(csv_file)
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)