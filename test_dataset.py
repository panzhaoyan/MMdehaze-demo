#!/usr/bin/env python3
"""
测试配对数据集和 batch_transform
"""

import sys
sys.path.insert(0, '/home/hello/wyn/paper/project/HYPIR')

from omegaconf import OmegaConf

config = OmegaConf.load('/home/hello/wyn/paper/project/HYPIR/configs/sd2_train_reside_paired.yaml')

# 创建数据集
from HYPIR.utils.common import instantiate_from_config
dataset = instantiate_from_config(config.data_config.train.dataset)

print(f"数据集长度: {len(dataset)}")

# 测试加载一个样本
sample = dataset[0]
print(f"Sample keys: {sample.keys()}")
print(f"HQ shape: {sample['hq'].shape}")
print(f"LQ shape: {sample['lq'].shape}")

# 创建 batch_transform
batch_transform = instantiate_from_config(config.data_config.train.batch_transform)

# 模拟 batch（复制样本）
batch = {
    "hq": sample["hq"].unsqueeze(0),
    "lq": sample["lq"].unsqueeze(0),
    "txt": [sample["txt"]]
}

print("\nAfter batch_transform:")
result = batch_transform(batch)
print(f"Result keys: {result.keys()}")
print(f"GT shape: {result['GT'].shape}")
print(f"LQ shape: {result['LQ'].shape}")
print("测试成功！")
