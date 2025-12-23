"""
数据预处理脚本：处理临床特征，特别是文本类别的病灶位置
"""
import pandas as pd
import numpy as np
from brlp import const

def encode_lesion_location(location_str):
    """
    将病灶位置的文本转换为数值编码
    
    Args:
        location_str: 病灶位置的文本，如 "basal_ganglia", "基底节区" 等
    
    Returns:
        int: 编码后的数值 (0-5)
    """
    if pd.isna(location_str):
        return const.LESION_LOCATION_MAP["unknown"]
    
    # 转为小写并去除空格
    location_str = str(location_str).lower().strip()
    
    # 中文到英文的映射（如果你的数据是中文）
    chinese_to_english = {
        "基底节": "basal_ganglia",
        "基底节区": "basal_ganglia",
        "丘脑": "thalamus",
        "脑叶": "lobar",
        "额叶": "lobar",
        "颞叶": "lobar",
        "顶叶": "lobar",
        "枕叶": "lobar",
        "脑干": "brainstem",
        "小脑": "cerebellum",
        "其他": "other",
        "混合": "other"
    }
    
    # 如果是中文，先转为英文
    for cn, en in chinese_to_english.items():
        if cn in location_str:
            location_str = en
            break
    
    # 模糊匹配英文
    if "basal" in location_str or "ganglia" in location_str:
        return const.LESION_LOCATION_MAP["basal_ganglia"]
    elif "thalamus" in location_str or "thalamic" in location_str:
        return const.LESION_LOCATION_MAP["thalamus"]
    elif "lobar" in location_str or "lobe" in location_str:
        return const.LESION_LOCATION_MAP["lobar"]
    elif "brainstem" in location_str or "brain stem" in location_str:
        return const.LESION_LOCATION_MAP["brainstem"]
    elif "cerebellum" in location_str or "cerebellar" in location_str:
        return const.LESION_LOCATION_MAP["cerebellum"]
    else:
        return const.LESION_LOCATION_MAP["other"]


def normalize_clinical_data(df):
    """
    归一化临床数据
    
    Args:
        df: pandas DataFrame,包含原始临床数据
    
    Returns:
        df: 归一化后的 DataFrame
    """
    df = df.copy()
    
    # 1. 年龄归一化
    df['age'] = (df['age'] - const.AGE_MIN) / const.AGE_DELTA
    
    # 2. 性别（已经是0/1，直接归一化）
    df['sex'] = (df['sex'] - const.SEX_MIN) / const.SEX_DELTA
    
    # 3. 血肿扩大速度（数值型）
    if 'hematoma_expansion' in df.columns:
        # 裁剪到合理范围
        df['hematoma_expansion'] = df['hematoma_expansion'].clip(
            const.HEMATOMA_EXPANSION_MIN, 
            const.HEMATOMA_EXPANSION_MAX
        )
        df['hematoma_expansion'] = (df['hematoma_expansion'] - const.HEMATOMA_EXPANSION_MIN) / const.HEMATOMA_EXPANSION_DELTA
    else:
        print("Warning: 'hematoma_expansion' column not found, setting to 0")
        df['hematoma_expansion'] = 0.0
    
    # 4. 病灶位置（文本类别 → 数值编码）
    if 'lesion_location' in df.columns:
        # 先编码为0-5
        df['lesion_location_encoded'] = df['lesion_location'].apply(encode_lesion_location)
        # 再归一化
        df['lesion_location'] = (df['lesion_location_encoded'] - const.LESION_LOCATION_MIN) / const.LESION_LOCATION_DELTA
    else:
        print("Warning: 'lesion_location' column not found, setting to 0")
        df['lesion_location'] = 0.0
    
    # 5. 脑室内出血量（数值型）
    if 'intraventricular' in df.columns:
        df['intraventricular'] = df['intraventricular'].clip(
            const.INTRAVENTRICULAR_MIN,
            const.INTRAVENTRICULAR_MAX
        )
        df['intraventricular'] = (df['intraventricular'] - const.INTRAVENTRICULAR_MIN) / const.INTRAVENTRICULAR_DELTA
    else:
        print("Warning: 'intraventricular' column not found, setting to 0")
        df['intraventricular'] = 0.0
    
    # 6. 中线移位距离（数值型）
    if 'midline_shift' in df.columns:
        df['midline_shift'] = df['midline_shift'].clip(
            const.MIDLINE_SHIFT_MIN,
            const.MIDLINE_SHIFT_MAX
        )
        df['midline_shift'] = (df['midline_shift'] - const.MIDLINE_SHIFT_MIN) / const.MIDLINE_SHIFT_DELTA
    else:
        print("Warning: 'midline_shift' column not found, setting to 0")
        df['midline_shift'] = 0.0
    
    # 7. 诊断（已经是0/1）
    df['diagnosis'] = (df['diagnosis'] - const.DIA_MIN) / const.DIA_DELTA
    
    # 8. 血肿体积（通常已经归一化）
    # 如果需要归一化，根据实际范围调整
    # df['hematoma'] = ...
    
    return df


def preprocess_dataset_csv(input_csv, output_csv):
    """
    完整的数据预处理流程
    
    Args:
        input_csv: 原始CSV文件路径
        output_csv: 处理后的CSV文件路径
    """
    print(f"Loading data from {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # 显示病灶位置的唯一值
    if 'lesion_location' in df.columns:
        print(f"\nUnique lesion locations before encoding:")
        print(df['lesion_location'].value_counts())
    
    # 归一化
    print("\nNormalizing data...")
    df = normalize_clinical_data(df)
    
    # 显示编码后的统计
    if 'lesion_location' in df.columns:
        print(f"\nLesion location distribution after encoding:")
        print(df['lesion_location'].value_counts())
    
    # 检查归一化后的范围
    print("\nNormalized value ranges:")
    for col in const.CONDITIONING_VARIABLES:
        if col in df.columns:
            print(f"  {col}: [{df[col].min():.3f}, {df[col].max():.3f}]")
    
    # 保存
    print(f"\nSaving processed data to {output_csv}...")
    df.to_csv(output_csv, index=False)
    print("Done!")
    
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_csv', required=True, help='原始CSV文件')
    parser.add_argument('--output_csv', required=True, help='处理后的CSV文件')
    
    args = parser.parse_args()
    
    preprocess_dataset_csv(args.input_csv, args.output_csv)