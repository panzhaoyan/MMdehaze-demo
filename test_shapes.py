#!/usr/bin/env python3
"""
测试训练流程中的数据形状
"""

import sys
sys.path.insert(0, '/home/hello/wyn/paper/project/HYPIR')

from omegaconf import OmegaConf
import torch

config = OmegaConf.load('/home/hello/wyn/paper/project/HYPIR/configs/sd2_train_reside_paired.yaml')

# 创建数据集
from HYPIR.utils.common import instantiate_from_config
dataset = instantiate_from_config(config.data_config.train.dataset)

print(f"数据集长度: {len(dataset)}")

# 加载一个样本
sample = dataset[0]
print(f"\nSample keys: {sample.keys()}")
print(f"HQ shape: {sample['hq'].shape}")
print(f"LQ shape: {sample['lq'].shape}")

# 创建 batch_transform
batch_transform = instantiate_from_config(config.data_config.train.batch_transform)

# 模拟 batch
batch = {
    "hq": sample["hq"].unsqueeze(0),
    "lq": sample["lq"].unsqueeze(0),
    "txt": [sample["txt"]]
}

# batch_transform
batch = batch_transform(batch)
print(f"\nAfter batch_transform:")
print(f"GT shape: {batch['GT'].shape}")
print(f"LQ shape: {batch['LQ'].shape}")

# 转换到训练格式
gt = (batch["GT"] * 2 - 1).float()
lq = (batch["LQ"] * 2 - 1).float()
print(f"\nAfter *2-1:")
print(f"gt shape: {gt.shape}")
print(f"lq shape: {lq.shape}")

print("\n测试成功！")
print(f"GT 期望输入到 D，形状应为 [batch, 3, H, W] = {gt.shape}")

