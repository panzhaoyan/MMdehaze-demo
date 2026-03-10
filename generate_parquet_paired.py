#!/usr/bin/env python3
"""
生成 HYPIR 训练所需的配对数据集 parquet 文件
"""

import os
import polars as pl

# 雾图目录（LQ）
lq_dir = "/data/wyn/new_learning/RESIDE-hazy"
# 清晰图目录（HQ）
hq_dir = "/data/wyn/new_learning/RESIDE-clear-sr/result"

# 收集图像文件
image_exts = (".jpg", ".jpeg", ".png")
lq_paths = []
hq_paths = []

for file in sorted(os.listdir(lq_dir)):
    if file.lower().endswith(image_exts):
        lq_path = os.path.join(lq_dir, file)
        hq_path = os.path.join(hq_dir, file)
        if os.path.exists(hq_path):
            lq_paths.append(lq_path)
            hq_paths.append(hq_path)

print(f"找到 {len(lq_paths)} 张配对图像")

# 创建 DataFrame
df = pl.from_dict({
    "lq_path": lq_paths,
    "hq_path": hq_paths,
    "prompt": [""] * len(lq_paths)  # 使用空 prompt
})

# 保存 parquet 文件
output_path = "/data/wyn/new_learning/hypir_reside_paired.parquet"
df.write_parquet(output_path)
print(f"已保存到: {output_path}")

