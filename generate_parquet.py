#!/usr/bin/env python3
"""
生成 HYPIR 训练所需的 parquet 文件
"""

import os
import polars as pl

# 清晰图像目录（作为 HQ）
hq_dir = "/data/wyn/new_learning/RESIDE-clear-sr/result"

# 收集图像文件
image_exts = (".jpg", ".jpeg", ".png")
image_paths = []

for file in os.listdir(hq_dir):
    if file.lower().endswith(image_exts):
        image_paths.append(os.path.join(hq_dir, file))

# 按文件名排序
image_paths = sorted(image_paths)

print(f"找到 {len(image_paths)} 张图像")

# 创建 DataFrame
df = pl.from_dict({
    "image_path": image_paths,
    "prompt": [""] * len(image_paths)  # 使用空 prompt
})

# 保存 parquet 文件
output_path = "/data/wyn/new_learning/hypir_reside.parquet"
df.write_parquet(output_path)
print(f"已保存到: {output_path}")

