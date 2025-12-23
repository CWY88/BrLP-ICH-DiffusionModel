#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
生成 dataset CSV：
- 扫描指定目录中的 .nii.gz 文件，
- image_path 写入每个文件的绝对路径，
- split 通过参考 CSV (按文件名匹配) 映射；若无匹配则使用默认值（默认 "training"）。

用法示例：
  python generate_dataset_csv.py \
      --dir . \
      --ref /BrLP/ICH-pred/ICH_data/ae_training.csv \
      --out dataset_generated.csv \
      --default-split training

递归扫描子目录：
  python generate_dataset_csv.py --dir . --recursive
"""

import os
import csv
import glob
import argparse
from typing import Dict, List
import pandas as pd


def build_ref_map(ref_csv: str) -> Dict[str, str]:
    """
    从参考 CSV 构造 {basename -> split} 的映射。
    参考 CSV 需要包含列：split, image_path
    """
    ref_map: Dict[str, str] = {}

    if not ref_csv:
        return ref_map

    if not os.path.exists(ref_csv):
        print(f"[WARN] 参考CSV不存在：{ref_csv}。将对未匹配文件使用默认 split。")
        return ref_map

    df = pd.read_csv(ref_csv)
    required = {"split", "image_path"}
    if not required.issubset(df.columns):
        raise SystemExit(f"[ERROR] {ref_csv} 缺少必须列：{','.join(sorted(required))}")

    # 后写覆盖前写（若同名文件多次出现）。如需“第一次出现为准”，可改为 setdefault。
    for sp, p in zip(df["split"], df["image_path"]):
        base = os.path.basename(str(p))
        ref_map[base] = str(sp)

    print(f"[INFO] 参考CSV载入完成：{ref_csv}（{len(ref_map)} 个文件名映射）")
    return ref_map


def list_nii_gz_files(root_dir: str, recursive: bool) -> List[str]:
    """
    列出 root_dir 下的 .nii.gz 文件。
    - non-recursive: 仅当前目录
    - recursive: 包含子目录
    返回绝对路径列表（未做存在性校验，因为 glob 已过滤）。
    """
    if recursive:
        paths: List[str] = []
        for r, _, files in os.walk(root_dir, topdown=True):
            for name in files:
                if name.endswith(".nii.gz"):
                    paths.append(os.path.abspath(os.path.join(r, name)))
        return sorted(paths)
    else:
        pattern = os.path.join(root_dir, "*.nii.gz")
        return sorted([os.path.abspath(p) for p in glob.glob(pattern)])


def write_dataset_csv(out_csv: str, rows: List[dict]) -> None:
    """
    写出两列 CSV：split,image_path
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as fw:
        writer = csv.DictWriter(fw, fieldnames=["split", "image_path"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="生成数据集 CSV（split,image_path）")
    parser.add_argument("--dir", default=".", help="扫描的根目录（默认：当前目录）")
    parser.add_argument("--ref", default="/BrLP/ICH-pred/ICH_data/ae_training.csv",
                        help="参考 CSV（包含 split,image_path），按文件名匹配")
    parser.add_argument("--out", default="dataset_generated.csv",
                        help="输出 CSV 路径（默认：dataset_generated.csv）")
    parser.add_argument("--default-split", default="training",
                        help="当参考CSV无匹配时使用的 split 值（默认：training）")
    parser.add_argument("--recursive", action="store_true",
                        help="递归扫描子目录（默认不递归）")
    args = parser.parse_args()

    ref_map = build_ref_map(args.ref)
    nii_paths = list_nii_gz_files(args.dir, args.recursive)

    rows = []
    hit = miss = 0
    for abs_path in nii_paths:
        base = os.path.basename(abs_path)
        split = ref_map.get(base, args.default_split)
        hit += int(base in ref_map)
        miss += int(base not in ref_map)
        rows.append({"split": split, "image_path": abs_path})

    write_dataset_csv(args.out, rows)

    print(f"[DONE] 写出 {args.out} 共 {len(rows)} 条；"
          f"匹配到参考split: {hit}，默认{args.default_split}: {miss}")


if __name__ == "__main__":
    main()
