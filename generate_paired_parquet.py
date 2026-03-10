#!/usr/bin/env python3
"""
生成 HYPIR 训练所需的配对数据 parquet 文件
RESIDE 数据集：hazy 和 clear 图像配对
"""

import os
import polars as pl

# 雾化图像目录（作为 LQ）
lq_dir = "/data/wyn/new_learning/RESIDE-hazy"
# 清晰图像目录（作为 HQ）
hq_dir = "/data/wyn/new_learning/RESIDE-clear-sr/result"

# 收集图像文件
image_exts = (".jpg", ".jpeg", ".png")
files = []

for file in os.listdir(lq_dir):
    if file.lower().endswith(image_exts):
        lq_path = os.path.join(lq_dir, file)
        hq_path = os.path.join(hq_dir, file)
        
        # 确保对应的 HQ 文件存在
        if os.path.exists(hq_path):
            files.append({
                "lq_path": file,  # 只保存文件名，prefix 在配置中指定
                "hq_path": file,
                "prompt": ""
            })

print(f"找到 {len(files)} 对配对图像")

# 创建 DataFrame
df = pl.from_dict({
    "lq_path": [f["lq_path"] for f in files],
    "hq_path": [f["hq_path"] for f in files],
    "prompt": [f["prompt"] for f in files]
})

# 保存 parquet 文件
output_path = "/data/wyn/new_learning/hypir_reside_paired.parquet"
df.write_parquet(output_path)
print(f"已保存到: {output_path}")

