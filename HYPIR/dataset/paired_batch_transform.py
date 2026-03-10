"""
配对数据的 BatchTransform
不进行额外的退化处理，直接使用原始的 hazy 图像作为 LQ
"""

from typing import Any, Dict, List
import torch


class PairedBatchTransform:
    """
    配对数据的 batch transform
    直接使用原始的 hazy 图像作为 LQ，不进行额外的退化处理
    """

    def __init__(
        self,
        hq_key: str = "hq",
        lq_key: str = "lq",
        extra_keys: List[str] = ["txt"],
        use_sharpener: bool = False,
    ):
        self.hq_key = hq_key
        self.lq_key = lq_key
        self.extra_keys = extra_keys
        self.use_sharpener = use_sharpener
        
        if self.use_sharpener:
            from HYPIR.dataset.utils import USMSharp
            self.usm_sharpener = USMSharp()
        else:
            self.usm_sharpener = None

    @torch.no_grad()
    def __call__(self, batch: Dict[str, torch.Tensor | List[str]]) -> Dict[str, torch.Tensor | List[str]]:
        hq = batch[self.hq_key]
        lq = batch[self.lq_key]
        
        # 可选：使用 USM 锐化
        if self.use_sharpener and self.usm_sharpener is not None:
            self.usm_sharpener.to(hq)
            hq = self.usm_sharpener(hq)
        
        # 直接返回 LQ 和 HQ
        batch = {
            "GT": hq,
            "LQ": lq,
            **{k: batch[k] for k in self.extra_keys if k in batch}
        }
        
        return batch

