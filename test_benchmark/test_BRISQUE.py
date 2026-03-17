#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import glob
import argparse
from pathlib import Path

import torch
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from cache_utils import configure_model_cache


def list_images(img_dir: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"]
    files = []
    for e in exts:
        files.extend(glob.glob(str(Path(img_dir) / e)))
    files = sorted(set(files))
    return [Path(f) for f in files]


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate BRISQUE (pyiqa) on a folder and export CSV."
    )
    parser.add_argument(
        "--input_dir",
        default="/home/hello/wyn/paper/project/new_learing/outputs/RTTS_stage2",
        help="待评测图片目录（默认为 stage2 推理输出：outputs/RTTS_stage2）"
    )
    parser.add_argument(
        "--output_csv",
        default="/home/hello/wyn/paper/project/new_learing/benchCsv/brisque_results.csv",
        help="输出 CSV 路径（默认写入 new_learing/benchCsv/brisque_results.csv）"
    )
    parser.add_argument(
        "--weight_path",
        default=None,
        help="可选：BRISQUE 本地权重路径（若留空，将尝试使用在线/缓存权重）"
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

    # 可选的离线模式
    os.environ.setdefault("HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE", "0"))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", os.environ.get("TRANSFORMERS_OFFLINE", "0"))

    try:
        import pyiqa
    except ImportError:
        print("[ERROR] 未找到 pyiqa，请先安装：pip install pyiqa")
        sys.exit(1)

    device = torch.device(args.device)
    if args.weight_path:
        metric = pyiqa.create_metric('brisque', device=device, pretrained_model_path=args.weight_path)
    else:
        metric = pyiqa.create_metric('brisque', device=device)
    metric.eval()

    files = list_images(input_dir)
    if not files:
        print(f"[ERROR] 在 {input_dir} 未找到图片。")
        sys.exit(1)

    rows = []
    sum_score = 0.0
    n_ok = 0
    n_fail = 0

    with torch.no_grad():
        for p in tqdm(files, desc="Evaluating BRISQUE"):
            try:
                s = metric(str(p))
                score = float(s)
                with Image.open(p) as img:
                    W, H = img.size
                rows.append({"path": str(p), "brisque": score, "width": W, "height": H})
                sum_score += score
                n_ok += 1
            except (UnidentifiedImageError, OSError) as e:
                n_fail += 1
                print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
            except Exception as e:
                n_fail += 1
                print(f"[WARN] 评测失败：{p} ({e})")

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    mean_score = (sum_score / n_ok) if n_ok > 0 else float("nan")
    print("\n===== BRISQUE 统计 =====")
    print(f"成功评测图片数: {n_ok} / {len(files)}（失败: {n_fail}）")
    print(f"平均值: {mean_score:.6f}")
    print(f"结果已保存: {output_csv.resolve()}")


if __name__ == "__main__":
    main()
