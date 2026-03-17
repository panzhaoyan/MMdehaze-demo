#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from cache_utils import configure_model_cache


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BRISQUE, CLIPIQA, LIQE, MANIQA, MUSIQ and QAlign on all images in a folder."
    )
    parser.add_argument(
        "--input_dir",
        default="/data1/zypan/MMdehaze/result/skip_V3_checkpoint_3000_rtts_100/result",
        help="Input directory containing images. Subdirectories are scanned recursively.",
    )
    parser.add_argument(
        "--output_csv",
        default="/data1/zypan/MMdehaze/result/skip_V3_checkpoint_3000_rtts_100/benchmark_scores.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=100,
        help="Optional limit on the number of images to evaluate after sorting.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda or cpu",
    )
    parser.add_argument(
        "--qalign_task",
        default="quality",
        choices=["quality", "aesthetic"],
        help="QAlign task type.",
    )
    parser.add_argument(
        "--musiq_variant",
        default="musiq",
        choices=["musiq", "musiq-ava", "musiq-paq2piq", "musiq-spaq"],
        help="MUSIQ variant.",
    )
    parser.add_argument(
        "--brisque_weight_path",
        default=None,
        help="Optional local BRISQUE weight path.",
    )
    parser.add_argument(
        "--musiq_weight_path",
        default=None,
        help="Optional local MUSIQ weight path.",
    )
    return parser.parse_args()


def list_images_recursive(img_dir: Path):
    files = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def build_metrics(device, brisque_weight_path=None, musiq_variant="musiq", musiq_weight_path=None):
    import pyiqa

    metrics = {}
    if brisque_weight_path:
        metrics["brisque"] = pyiqa.create_metric(
            "brisque", device=device, pretrained_model_path=brisque_weight_path
        )
    else:
        metrics["brisque"] = pyiqa.create_metric("brisque", device=device)

    metrics["clipiqa"] = pyiqa.create_metric("clipiqa", device=device)
    metrics["liqe"] = pyiqa.create_metric("liqe", device=device)
    metrics["maniqa"] = pyiqa.create_metric("maniqa", device=device)
    if musiq_weight_path:
        metrics["musiq"] = pyiqa.create_metric(
            musiq_variant, device=device, pretrained_model_path=musiq_weight_path
        )
    else:
        metrics["musiq"] = pyiqa.create_metric(musiq_variant, device=device)
    metrics["qalign"] = pyiqa.create_metric("qalign", device=device)

    for metric in metrics.values():
        metric.eval()
    return metrics


def evaluate_image(image_path: Path, metrics, qalign_task):
    with Image.open(image_path):
        pass

    return {
        "brisque": float(metrics["brisque"](str(image_path))),
        "clipiqa": float(metrics["clipiqa"](str(image_path))),
        "liqe": float(metrics["liqe"](str(image_path))),
        "maniqa": float(metrics["maniqa"](str(image_path))),
        "musiq": float(metrics["musiq"](str(image_path))),
        f"qalign_{qalign_task}": float(metrics["qalign"](str(image_path), task_=qalign_task).item()),
    }


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_csv = Path(args.output_csv)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    cache_root = configure_model_cache()
    print(f"[INFO] Model cache root: {cache_root}")

    try:
        import pyiqa  # noqa: F401
        import pyiqa.utils.download_util as pyiqa_download_util
    except ImportError as exc:
        raise ImportError("pyiqa is required. Install it first in the current environment.") from exc

    pyiqa_cache_dir = Path(cache_root) / "torch" / "hub" / "pyiqa"
    pyiqa_cache_dir.mkdir(parents=True, exist_ok=True)
    pyiqa_download_util.DEFAULT_CACHE_DIR = str(pyiqa_cache_dir)
    print(f"[INFO] pyiqa cache dir: {pyiqa_download_util.DEFAULT_CACHE_DIR}")

    device = torch.device(args.device)
    metrics = build_metrics(
        device=device,
        brisque_weight_path=args.brisque_weight_path,
        musiq_variant=args.musiq_variant,
        musiq_weight_path=args.musiq_weight_path,
    )

    files = list_images_recursive(input_dir)
    if not files:
        raise RuntimeError(f"No images found under: {input_dir}")
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError(f"--max_images must be a positive integer, got: {args.max_images}")
        files = files[: args.max_images]

    rows = []
    failed = 0
    with torch.no_grad():
        for image_path in tqdm(files, desc="Evaluating all metrics"):
            try:
                rows.append(evaluate_image(image_path, metrics, args.qalign_task))
            except (UnidentifiedImageError, OSError) as exc:
                failed += 1
                print(f"[WARN] Skip unreadable file: {image_path} ({exc})")
            except Exception as exc:
                failed += 1
                print(f"[WARN] Failed on {image_path}: {exc}")

    if not rows:
        raise RuntimeError("No valid images were evaluated successfully.")

    df = pd.DataFrame(rows)
    df = pd.DataFrame([df.mean(numeric_only=True).to_dict()])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Saved CSV: {output_csv.resolve()}")
    print(f"Processed: {len(rows)} / {len(files)} | Failed: {failed}")


if __name__ == "__main__":
    main()
