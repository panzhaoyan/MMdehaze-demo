#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
from pathlib import Path
import glob

import torch
import pandas as pd
from PIL import Image, UnidentifiedImageError
import torchvision.transforms.functional as TF
from tqdm import tqdm
import pyiqa


def list_images(img_dir: Path):
    """列出指定目录下的所有图片文件"""
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"]
    files = []
    for e in exts:
        files.extend(glob.glob(str(img_dir / e)))
    files = sorted(files)
    return [Path(f) for f in files]


def load_image_as_tensor(p: Path, device):
    """将图片文件加载为张量"""
    img = Image.open(p).convert("RGB")
    t = TF.to_tensor(img).to(device)  # [C,H,W], [0,1]
    return t, img.size  # (W,H)


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate BRISQUE (pyiqa) on a folder using LOCAL weights only (Original version)."
    )
    parser.add_argument("--weight_path", default="/data/8T/zypan/Learning/test_RTTS/BRISQUE/brisque_svm_weights.pth",
                        help="本地 BRISQUE 权重文件路径")
    parser.add_argument("--input_dir", default="/data/8T/zypan/Learning/RTTS/output",
                        help="待评测图片目录")
    parser.add_argument("--output_csv", default="brisque_results.csv",
                        help="输出 CSV 路径")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    weight_path = Path(args.weight_path)
    input_dir = Path(args.input_dir)
    output_csv = Path(args.output_csv)

    # 检查权重文件是否存在
    if not weight_path.is_file():
        print(f"[ERROR] 未找到权重文件: {weight_path}")
        sys.exit(1)

    # 设置离线模式
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # 创建BRISQUE模型，使用本地权重
    device = torch.device(args.device)
    metric = pyiqa.create_metric(
        'brisque',
        device=device,
        pretrained_model_path=str(weight_path)
    )
    metric.eval()

    # 设置original版本的参数（这是解决问题的关键）
    # 这些参数是original版本BRISQUE模型必需的，不能省略
    metric.net.gamma = 0.05      # RBF核参数
    metric.net.rho = -153.591    # SVM偏置项
    metric.net.scale = 1.0       # 特征缩放因子

    print(f"[INFO] BRISQUE (original) 参数 -> gamma=0.05, rho=-153.591, scale=1.0")

    # 获取图片文件列表
    files = list_images(input_dir)
    if not files:
        print(f"[ERROR] 在 {input_dir} 未找到图片。")
        sys.exit(1)

    # 评估图片
    rows = []
    sum_score = 0.0
    n_ok = 0
    n_fail = 0

    with torch.no_grad():
        for p in tqdm(files, desc="Evaluating BRISQUE"):
            try:
                x, (W, H) = load_image_as_tensor(p, device)  # [C,H,W]
            except (UnidentifiedImageError, OSError) as e:
                n_fail += 1
                print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
                continue

            x = x.unsqueeze(0)  # [1,C,H,W]
            # 使用pyiqa的标准API进行评估
            score = float(metric(x).item())

            rows.append({"path": str(p), "brisque": score, "width": W, "height": H})
            sum_score += score
            n_ok += 1

    # 保存结果到CSV
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # 计算并打印平均值
    mean_score = (sum_score / n_ok) if n_ok > 0 else float("nan")

    print("\n===== BRISQUE 统计 =====")
    print(f"成功评测图片数: {n_ok} / {len(files)}（读取失败: {n_fail}）")
    print(f"普通平均值: {mean_score:.6f}")
    print(f"结果已保存: {output_csv.resolve()}")


if __name__ == "__main__":
    main()
