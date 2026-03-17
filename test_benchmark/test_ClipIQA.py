#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import glob
import argparse
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
from PIL import Image, UnidentifiedImageError

from cache_utils import configure_model_cache


def list_images(img_dir: Path):
    exts = ('*.png','*.jpg','*.jpeg','*.bmp','*.webp')
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(str(img_dir), ext))
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate CLIPIQA (pyiqa) on a folder and export CSV."
    )
    parser.add_argument(
        "--input_dir",
        default="/home/hello/wyn/paper/project/new_learing/outputs/RTTS_stage2",
        help="待评测图片目录（默认为 stage2 推理输出：outputs/RTTS_stage2）"
    )
    parser.add_argument(
        "--output_csv",
        default="/home/hello/wyn/paper/project/new_learing/benchCsv/results_clipiqa.csv",
        help="输出 CSV 路径（默认写入 new_learing/benchCsv/results_clipiqa.csv）"
    )
    parser.add_argument(
        "--variant",
        default="clipiqa",
        choices=["clipiqa", "clipiqa+", "clipiqa+_vitL14_512", "clipiqa+_rn50_512"],
        help="CLIPIQA 变体（默认 clipiqa）"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda 或 cpu"
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_csv = Path(args.output_csv)
    if not input_dir.is_dir():
        print(f"[ERROR] 输入目录不存在: {input_dir}")
        sys.exit(1)

    cache_root = configure_model_cache()
    print(f"[INFO] Model cache root: {cache_root}")

    try:
        import pyiqa
    except ImportError:
        print("[ERROR] 未找到 pyiqa，请先安装：pip install pyiqa")
        sys.exit(1)

    device = torch.device(args.device)
    
    # 尝试创建指标，如果遇到 SHA256 校验错误，提供解决方案
    try:
        metric = pyiqa.create_metric(args.variant, device=device)
    except RuntimeError as e:
        if "SHA256 checksum" in str(e) or "checksum" in str(e).lower():
            print("\n" + "=" * 60)
            print("[ERROR] 模型文件 SHA256 校验失败（可能是下载不完整或缓存损坏）")
            print("=" * 60)
            print("\n解决方案：")
            print("1. 清除损坏的缓存文件：")
            print("   python utils/fix_clipiqa_cache.py")
            print("\n2. 或者手动清除缓存：")
            print("   rm -rf ~/.cache/pyiqa")
            print("   rm -rf ~/.cache/torch/hub/clip")
            print("\n3. 然后重新运行此脚本")
            print("=" * 60)
            sys.exit(1)
        else:
            raise

    img_paths = list_images(input_dir)
    if not img_paths:
        print(f"[ERROR] 在 {input_dir} 未找到图片。")
        sys.exit(1)

    rows = []
    scores = []
    for p in tqdm(img_paths, desc="Evaluating CLIPIQA"):
        try:
            s = metric(p)
            score = float(s)
            with Image.open(p) as img:
                W, H = img.size
            rows.append({"path": str(p), "clipiqa": score, "width": W, "height": H})
            scores.append(score)
        except (UnidentifiedImageError, OSError) as e:
            print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
        except Exception as e:
            print(f"[WARN] 评测失败：{p} ({e})")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")

    valid_scores = [s for s in scores if isinstance(s, (int, float))]
    print(f"Saved: {output_csv} | images={len(img_paths)} | lower_better={metric.lower_better}")
    if valid_scores:
        mean_score = float(np.mean(valid_scores))
        weighted_mean_score = float(np.average(valid_scores, weights=None))
        print(f"Mean Score: {mean_score:.4f} | Weighted Mean: {weighted_mean_score:.4f}")
    else:
        print("No valid scores to calculate mean.")


if __name__ == "__main__":
    main()
