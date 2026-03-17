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
    """列出指定目录下的所有图片文件"""
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"]
    files = []
    for e in exts:
        files.extend(glob.glob(str(Path(img_dir) / e)))
    files = sorted(set(files))
    return [Path(f) for f in files]


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate Q-Align (via pyiqa) on a folder and export CSV."
    )
    parser.add_argument(
        "--input_dir",
        default="/home/hello/wyn/paper/project/new_learing/outputs/RTTS_stage2",
        help="待评测图片目录（默认为 stage2 推理输出：outputs/RTTS_stage2）"
    )
    parser.add_argument(
        "--output_csv",
        default="/home/hello/wyn/paper/project/new_learing/benchCsv/qalign_results.csv",
        help="输出 CSV 路径（默认写入 new_learing/benchCsv/qalign_results.csv）"
    )
    parser.add_argument(
        "--task",
        default="quality",
        choices=["quality", "aesthetic"],
        help="Q-Align 任务类型: quality (图像质量) 或 aesthetic (美学质量)"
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
        print("[INFO] 或使用：pip install git+https://github.com/chaofengc/IQA-PyTorch.git")
        sys.exit(1)

    device = torch.device(args.device)

    # 使用 pyiqa 创建 Q-Align 指标
    print(f"[INFO] 创建 Q-Align 指标 (task={args.task})...")
    metric = pyiqa.create_metric('qalign', device=device)
    metric.eval()

    print(f"[INFO] 设备: {device}")
    print(f"[INFO] 任务类型: {args.task}")
    print(f"[INFO] lower_better: {metric.lower_better}")

    files = list_images(input_dir)
    if not files:
        print(f"[ERROR] 在 {input_dir} 未找到图片。")
        sys.exit(1)

    rows = []
    sum_score = 0.0
    n_ok = 0
    n_fail = 0

    with torch.no_grad():
        for p in tqdm(files, desc="Evaluating Q-Align"):
            try:
                # 使用 pyiqa 的标准 API 进行评估，传递 task_ 参数
                score = metric(str(p), task_=args.task)
                score = float(score.item())

                with Image.open(p) as img:
                    W, H = img.size
                rows.append({"path": str(p), f"qalign_{args.task}": score, "width": W, "height": H})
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
    print("\n===== Q-Align 统计 =====")
    print(f"成功评测图片数: {n_ok} / {len(files)}（失败: {n_fail}）")
    print(f"任务类型: {args.task}")
    print(f"平均值: {mean_score:.6f}")
    print(f"结果已保存: {output_csv.resolve()}")


if __name__ == "__main__":
    main()
