import os
import csv
import glob
import torch
import pyiqa
from pathlib import Path
import numpy as np

# ==================== 用户自定义设置 ====================
img_dir = '/data/8T/zypan/Learning/RTTS/output'  # 图像目录
out_csv = 'results_clipiqa.csv'                  # 输出 CSV 文件名
# ======================================================

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 创建 CLIPIQA 指标 (使用默认的在线权重下载)
# CLIPIQA有多个变体:
# - 'clipiqa' (默认)
# - 'clipiqa+' 
# - 'clipiqa+_vitL14_512'
# - 'clipiqa+_rn50_512'
metric = pyiqa.create_metric('clipiqa', device=device)

# 获取所有图像路径
img_paths = []
for ext in ('*.png','*.jpg','*.jpeg','*.bmp','*.webp'):
    img_paths += glob.glob(os.path.join(img_dir, ext))

# 开始处理
rows = [('filename','clipiqa_score')]
scores = []  # 用于计算平均分
for p in img_paths:
    try:
        s = metric(p)
        score = float(s)
        rows.append((os.path.basename(p), score))
        scores.append(score)
    except Exception as e:
        rows.append((os.path.basename(p), f'ERROR:{e}'))

# 保存结果
with open(out_csv, 'w', newline='') as f:
    csv.writer(f).writerows(rows)

# 计算并打印加权平均分
valid_scores = [s for s in scores if isinstance(s, (int, float))]
if valid_scores:
    # 简单平均分
    mean_score = np.mean(valid_scores)
    # 加权平均分（这里使用简单的均匀权重，如需自定义权重可修改）
    weighted_mean_score = np.average(valid_scores, weights=None)  # 均匀权重
    print(f'Saved: {out_csv} | images={len(img_paths)} | lower_better={metric.lower_better}')
    print(f'Mean Score: {mean_score:.4f} | Weighted Mean Score: {weighted_mean_score:.4f}')
else:
    print(f'Saved: {out_csv} | images={len(img_paths)} | lower_better={metric.lower_better}')
    print('No valid scores to calculate mean.')