#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
from pathlib import Path
import glob
import warnings

import torch
import pandas as pd
from PIL import Image, UnidentifiedImageError
import torchvision.transforms.functional as TF
from tqdm import tqdm

from cache_utils import configure_model_cache


def list_images(img_dir: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"]
    files = []
    for e in exts:
        files.extend(glob.glob(str(Path(img_dir) / e)))
    files = sorted(set(files))
    return [Path(f) for f in files]


def load_image_as_tensor(p: Path, device):
    # BRISQUE 不强制最短边≥224；保持原尺寸用于面积权重
    img = Image.open(p).convert("RGB")
    t = TF.to_tensor(img).to(device)  # [C,H,W], [0,1]
    return t, img.size  # (W, H)


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate LIQE (pyiqa) on a folder and export CSV."
    )
    parser.add_argument(
        "--input_dir",
        default="/home/hello/wyn/paper/project/new_learing/outputs/RTTS_stage2",
        help="待评测图片目录（默认为 stage2 推理输出：outputs/RTTS_stage2）"
    )
    parser.add_argument(
        "--output_csv",
        default="/home/hello/wyn/paper/project/new_learing/benchCsv/liqe_results.csv",
        help="输出 CSV 路径（默认写入 new_learing/benchCsv/liqe_results.csv）"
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

    # 强制离线（如需）
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    warnings.filterwarnings("ignore")
    import pyiqa

    device = torch.device(args.device)
    metric = pyiqa.create_metric('liqe', device=device)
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
        for p in tqdm(files, desc="Evaluating LIQE"):
            try:
                score = float(metric(str(p)))
                with Image.open(p) as img:
                    W, H = img.size
                rows.append({"path": str(p), "liqe": score, "width": W, "height": H})
                sum_score += score
                n_ok += 1
            except (UnidentifiedImageError, OSError) as e:
                n_fail += 1
                print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
            except Exception as e:
                n_fail += 1
                print(f"[WARN] 评测失败：{p} ({e})")

    # 写 CSV
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # 打印统计
    mean_score = (sum_score / n_ok) if n_ok > 0 else float("nan")
    print("\n===== LIQE 统计 =====")
    print(f"成功评测图片数: {n_ok} / {len(files)}（失败: {n_fail}）")
    print(f"平均值: {mean_score:.6f}")
    print(f"结果已保存: {output_csv.resolve()}")


if __name__ == "__main__":
    main()
