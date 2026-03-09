import os
import csv
import glob
import torch
import pyiqa
from pathlib import Path
import numpy as np

# ==================== 用户自定义设置 ====================
img_dir = '/data/8T/zypan/Learning/RTTS/output'  # 图像目录
out_csv = 'results_musiq.csv'                    # 输出 CSV 文件名
local_model_path = '/data/8T/zypan/Learning/test_RTTS/MUSIQ/musiq_koniq_ckpt-e95806b9.pth'
# ======================================================

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 定义本地模型文件路径

# Monkey patch pyiqa的load_pretrained_network函数以使用本地模型文件
import pyiqa.archs.arch_util
original_load_pretrained_network = pyiqa.archs.arch_util.load_pretrained_network

def load_local_model(net, model_path, net_key=None):
    """使用本地模型文件加载权重"""
    # 检查是否是MUSIQ模型的加载请求
    if 'musiq' in model_path.lower() or 'MUSIQ' in model_path:
        print(f"使用本地模型文件: {local_model_path}")
        original_load_pretrained_network(net, local_model_path, net_key)
    else:
        # 对于其他模型，使用原始加载函数
        original_load_pretrained_network(net, model_path, net_key)

# 替换原始函数
pyiqa.archs.arch_util.load_pretrained_network = load_local_model

# 创建 MUSIQ 指标 (将使用本地权重)
# MUSIQ有多个变体:
# - 'musiq' (默认，对应KONIQ-10k数据集训练的模型)
# - 'musiq-ava' (对应AVA数据集训练的模型)
# - 'musiq-paq2piq' (对应PaQ-2-PiQ数据集训练的模型)
# - 'musiq-spaq' (对应SPAQ数据集训练的模型)
metric = pyiqa.create_metric('musiq', device=device)

# 获取所有图像路径
img_paths = []
for ext in ('*.png','*.jpg','*.jpeg','*.bmp','*.webp'):
    img_paths += glob.glob(os.path.join(img_dir, ext))

# 开始处理
rows = [('filename','musiq_score')]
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