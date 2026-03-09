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
        description="Batch evaluate Q-Align on a folder (quality or aesthetic task)."
    )
    parser.add_argument(
        "--input_dir",
        default="/data/8T/zypan/Learning/RTTS/output",
        help="待评测图片目录"
    )
    parser.add_argument(
        "--output_csv",
        default="qalign_results.csv",
        help="输出 CSV 路径"
    )
    parser.add_argument(
        "--task",
        default="quality",
        choices=["quality", "aesthetic"],
        help="Q-Align 任务类型: quality (图像质量) 或 aesthetic (美学质量)"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_csv = Path(args.output_csv)

    # 设置设备
    device = torch.device(args.device)

    # 设置离线模式（如果需要使用本地模型）
    # os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # 创建 Q-Align 指标
    print(f"[INFO] 创建 Q-Align 指标 (task={args.task})...")
    metric = pyiqa.create_metric('qalign', device=device, task=args.task)
    metric.eval()

    print(f"[INFO] 设备: {device}")
    print(f"[INFO] 任务类型: {args.task}")
    print(f"[INFO] lower_better: {metric.lower_better}")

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
        for p in tqdm(files, desc="Evaluating Q-Align"):
            try:
                x, (W, H) = load_image_as_tensor(p, device)  # [C,H,W]
            except (UnidentifiedImageError, OSError) as e:
                n_fail += 1
                print(f"[WARN] 跳过无法读取的文件：{p} ({e})")
                continue

            x = x.unsqueeze(0)  # [1,C,H,W]
            # 使用 pyiqa 的标准 API 进行评估
            score = float(metric(x).item())

            rows.append({"path": str(p), f"qalign_{args.task}": score, "width": W, "height": H})
            sum_score += score
            n_ok += 1

    # 保存结果到 CSV
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # 计算并打印平均值
    mean_score = (sum_score / n_ok) if n_ok > 0 else float("nan")

    print("\n===== Q-Align 统计 =====")
    print(f"成功评测图片数: {n_ok} / {len(files)}（读取失败: {n_fail}）")
    print(f"任务类型: {args.task}")
    print(f"普通平均值: {mean_score:.6f}")
    print(f"结果已保存: {output_csv.resolve()}")


if __name__ == "__main__":
    main()




