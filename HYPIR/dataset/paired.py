"""
配对的 haze-clear 数据集
用于加载 RESIDE 数据集中的 hazy 和 clear 图像对
"""

import os
import io
from typing import Dict, Optional, List
import random

import numpy as np
import torch
from torch.utils import data
from PIL import Image

from HYPIR.dataset.utils import augment
from HYPIR.utils.common import instantiate_from_config


class PairedDataset(data.Dataset):
    """
    配对数据集：直接从两个目录加载 hazy 和 clear 图像
    - LQ (低质量): hazy 图像
    - HQ (高质量): clear 图像
    """

    def __init__(
        self,
        file_meta,
        file_backend_cfg,
        out_size,
        crop_type,
        use_hflip,
        use_rot,
        lq_prefix: str = "",
        hq_prefix: str = "",
        p_empty_prompt: float = 0.0,
        return_file_name: bool = False,
    ):
        super(PairedDataset, self).__init__()
        self.file_meta = file_meta
        self.image_files = self._load_file_meta(file_meta)
        self.file_backend = instantiate_from_config(file_backend_cfg)
        self.out_size = out_size
        self.crop_type = crop_type
        assert self.crop_type in ["none", "center", "random"]

        self.lq_prefix = lq_prefix
        self.hq_prefix = hq_prefix
        self.p_empty_prompt = p_empty_prompt
        self.return_file_name = return_file_name

    def _load_file_meta(self, file_meta: Dict[str, str]) -> List[Dict[str, str]]:
        """加载文件列表，支持从 parquet 或 txt 文件加载"""
        import polars as pl
        
        files = []
        file_list_path = file_meta["file_list"]
        image_path_key = file_meta["image_path_key"]
        prompt_key = file_meta["prompt_key"]
        
        ext = os.path.splitext(file_list_path)[1].lower()
        
        if ext == ".parquet":
            df = pl.read_parquet(file_list_path)
            for row in df.iter_rows(named=True):
                files.append({
                    "lq_path": row.get("lq_path", ""),
                    "hq_path": row.get("hq_path", row.get(image_path_key, "")),
                    "prompt": row.get(prompt_key, ""),
                })
        elif ext == ".txt" or ext == ".list":
            with open(file_list_path, "r") as fp:
                for line in fp:
                    line = line.strip()
                    if line:
                        parts = line.split(",")
                        if len(parts) >= 2:
                            files.append({
                                "lq_path": parts[0].strip(),
                                "hq_path": parts[1].strip(),
                                "prompt": "",
                            })
                        else:
                            files.append({
                                "lq_path": parts[0].strip(),
                                "hq_path": parts[0].strip(),
                                "prompt": "",
                            })
        else:
            raise ValueError(f"Unsupported file list type: {ext}")
        
        return files

    def load_image(self, image_path: str, max_retry: int = 5) -> Optional[np.ndarray]:
        """加载图像"""
        image_bytes = None
        while image_bytes is None:
            if max_retry == 0:
                return None
            try:
                image_bytes = self.file_backend.get(image_path)
            except:
                return None
            max_retry -= 1
            if image_bytes is None:
                import time
                time.sleep(0.5)

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except:
            return None

        if self.crop_type != "none":
            from HYPIR.dataset.utils import center_crop_arr, random_crop_arr
            if image.height == self.out_size and image.width == self.out_size:
                image = np.array(image)
            else:
                if self.crop_type == "center":
                    image = center_crop_arr(image, self.out_size)
                elif self.crop_type == "random":
                    image = random_crop_arr(image, self.out_size, min_crop_frac=0.7)
        else:
            image = np.array(image)
        
        return image

    @torch.no_grad()
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # 加载配对的图像
        img_lq = None
        img_hq = None
        
        while img_lq is None or img_hq is None:
            image_file = self.image_files[index]
            lq_path = os.path.join(self.lq_prefix, image_file["lq_path"])
            hq_path = os.path.join(self.hq_prefix, image_file["hq_path"])
            prompt = image_file["prompt"]
            
            img_lq = self.load_image(lq_path)
            img_hq = self.load_image(hq_path)
            
            if img_lq is None or img_hq is None:
                print(f"failed to load pair, try another image")
                index = random.randint(0, len(self) - 1)

        # BGR to RGB, [0, 255] to [0, 1], HWC to CHW
        img_lq = (img_lq[..., ::-1] / 255.0).astype(np.float32)
        img_hq = (img_hq[..., ::-1] / 255.0).astype(np.float32)
        
        # 随机空 prompt
        if np.random.uniform() < self.p_empty_prompt:
            prompt = ""

        # 数据增强
        img_lq = augment(img_lq, use_hflip=self.use_hflip, use_rot=self.use_rot)
        img_hq = augment(img_hq, use_hflip=self.use_hflip, use_rot=self.use_rot)

        # 转换为 tensor
        img_lq = torch.from_numpy(img_lq[..., ::-1].transpose(2, 0, 1).copy()).float()
        img_hq = torch.from_numpy(img_hq[..., ::-1].transpose(2, 0, 1).copy()).float()

        # 创建虚拟的 kernel（虽然不用于退化，但 batch_transform 需要）
        kernel_size = 21
        kernel = torch.zeros(kernel_size, kernel_size).float()
        kernel[kernel_size // 2, kernel_size // 2] = 1
        sinc_kernel = kernel.clone()

        data = {
            "hq": img_hq,
            "lq": img_lq,  # 原始的 hazy 图像作为 LQ
            "kernel1": kernel,
            "kernel2": kernel,
            "sinc_kernel": sinc_kernel,
            "txt": prompt,
        }
        
        if self.return_file_name:
            data["filename"] = os.path.basename(hq_path)
            
        return data

    def __len__(self) -> int:
        return len(self.image_files)

