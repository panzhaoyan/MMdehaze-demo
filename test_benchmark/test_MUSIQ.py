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

def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate MUSIQ (pyiqa) on a folder and export CSV."
    )
    parser.add_argument(
        "--input_dir",
        default="/home/hello/wyn/paper/project/new_learing/outputs/RTTS_stage2",
        help="待评测图片目录（默认为 stage2 推理输出：outputs/RTTS_stage2）"
    )
    parser.add_argument(
        "--output_csv",
        default="/home/hello/wyn/paper/project/new_learing/benchCsv/results_musiq.csv",
        help="输出 CSV 路径（默认写入 new_learing/benchCsv/results_musiq.csv）"
    )
    parser.add_argument(
        "--local_model_path",
        default=None,
        help="可选：本地 MUSIQ 权重路径（如提供将优先使用）"
    )
    parser.add_argument(
        "--variant",
        default="musiq",
        choices=["musiq", "musiq-ava", "musiq-paq2piq", "musiq-spaq"],
        help="MUSIQ 变体（默认 musiq）"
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
    if args.local_model_path:
        metric = pyiqa.create_metric(args.variant, device=device, pretrained_model_path=args.local_model_path)
    else:
        metric = pyiqa.create_metric(args.variant, device=device)

    img_paths = []
    for ext in ('*.png','*.jpg','*.jpeg','*.bmp','*.webp'):
        img_paths += glob.glob(os.path.join(str(input_dir), ext))

    rows = []
    scores = []
    for p in tqdm(img_paths, desc="Evaluating MUSIQ"):
        try:
            s = metric(p)
            score = float(s)
            with Image.open(p) as img:
                W, H = img.size
            rows.append({"path": str(p), "musiq": score, "width": W, "height": H})
            scores.append(score)
        except (UnidentifiedImageError, OSError) as e:
            print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
        except Exception as e:
            print(f"[WARN] 评测失败：{p} ({e})")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")

    valid_scores = [s for s in scores if isinstance(s, (int, float))]
    if valid_scores:
        mean_score = float(np.mean(valid_scores))
        weighted_mean_score = float(np.average(valid_scores, weights=None))
        print(f"Saved: {output_csv} | images={len(img_paths)} | lower_better={metric.lower_better}")
        print(f"Mean Score: {mean_score:.4f} | Weighted Mean Score: {weighted_mean_score:.4f}")
    else:
        print(f"Saved: {output_csv} | images={len(img_paths)} | lower_better={metric.lower_better}")
        print("No valid scores to calculate mean.")

if __name__ == "__main__":
    main()
