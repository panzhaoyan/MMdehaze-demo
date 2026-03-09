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
        description="Batch evaluate BRISQUE (pyiqa) on a folder using LOCAL weights only, with gamma-compat patch."
    )
    parser.add_argument("--weight_path",
                        default="/data/8T/zypan/Learning/test_RTTS/BRISQUE/brisque_svm_weights.pth",
                        help="本地 BRISQUE 权重文件路径")
    parser.add_argument("--input_dir",
                        default="/data/8T/zypan/Learning/RTTS/output",
                        help="待评测图片目录")
    parser.add_argument("--output_csv",
                        default="brisque_results.csv",
                        help="输出 CSV 路径")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cuda 或 cpu")
    args = parser.parse_args()

    weight_path = Path(args.weight_path)
    input_dir = Path(args.input_dir)
    output_csv = Path(args.output_csv)

    if not weight_path.is_file():
        print(f"[ERROR] 未找到权重文件: {weight_path}")
        sys.exit(1)

    # 强制离线，避免任何联网尝试
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    warnings.filterwarnings("ignore")
    import pyiqa

    device = torch.device(args.device)
    metric = pyiqa.create_metric(
        'brisque',
        device=device,
        pretrained_model_path=str(weight_path)  # 关键：强制读取本地权重
    )
    metric.eval()

    # 兼容补丁：某些 pyiqa 版本未在 __init__ 初始化 gamma，forward 会访问 self.gamma
    if not hasattr(metric.net, 'gamma'):
        metric.net.gamma = None       # 或者设为 1.0，效果等价于不做 gamma 校正

    files = list_images(input_dir)
    if not files:
        print(f"[ERROR] 在 {input_dir} 未找到图片。")
        sys.exit(1)

    rows = []
    sum_score = 0.0
    sum_weighted = 0.0
    sum_area = 0.0
    n_ok = 0
    n_fail = 0

    with torch.no_grad():
        for p in tqdm(files, desc="Evaluating BRISQUE"):
            try:
                x, (W, H) = load_image_as_tensor(p, device)   # [C,H,W]
            except (UnidentifiedImageError, OSError) as e:
                n_fail += 1
                print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
                continue

            x = x.unsqueeze(0)  # [1,C,H,W]
            score = float(metric(x).item())

            rows.append({"path": str(p), "brisque": score, "width": W, "height": H})
            sum_score += score
            area = float(W * H)
            sum_weighted += score * area
            sum_area += area
            n_ok += 1

    # 写 CSV
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # 打印统计
    mean_score = (sum_score / n_ok) if n_ok > 0 else float("nan")
    area_weighted_mean = (sum_weighted / sum_area) if sum_area > 0 else float("nan")

    print("\n===== BRISQUE 统计 =====")
    print(f"成功评测图片数: {n_ok} / {len(files)}（读取失败: {n_fail}）")
    print(f"普通平均值: {mean_score:.6f}")
    print(f"面积加权平均值: {area_weighted_mean:.6f}")
    print(f"结果已保存: {output_csv.resolve()}")


if __name__ == "__main__":
    main()
