import os
import polars as pl

# 清晰图像目录（用作训练的高质量图像）
image_dir = "/data/wyn/new_learning/RESIDE-clear-sr/result"

# 收集图像文件
image_exts = (".jpg", ".jpeg", ".png")
image_paths = []
for root, dirs, files in os.walk(image_dir):
    for file in files:
        if file.lower().endswith(image_exts):
            image_paths.append(os.path.join(root, file))

# 按文件名排序（确保和 hazy 图像对应）
image_paths = sorted(image_paths)

print(f"Found {len(image_paths)} images")

# 创建 dataframe，使用空 prompt
df = pl.from_dict({
    "image_path": image_paths,
    "prompt": [""] * len(image_paths)
})

# 保存为 parquet 文件
output_path = "/data/wyn/new_learning/RESIDE_clear.parquet"
df.write_parquet(output_path)
print(f"Saved to {output_path}")

