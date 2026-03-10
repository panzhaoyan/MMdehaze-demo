"""
配对数据集：用于加载 hazy-clear 图像对
"""

from typing import Dict, Optional, List
import io
import os
import random
import math

import numpy as np
import torch
from torch.utils import data
from PIL import Image

from HYPIR.dataset.utils import augment, center_crop_arr, random_crop_arr
from HYPIR.utils.common import instantiate_from_config


class PairedDehazeDataset(data.Dataset):
    """配对数据集，用于加载 hazy 和 clear 图像对"""

    def __init__(
        self,
        file_meta,
        file_backend_cfg,
        lq_dir,  # hazy 图像目录
        hq_dir,  # clear 图像目录
        out_size,
        hq_out_size=None,  # 高清图的输出尺寸，如果为None则使用out_size
        crop_type="center",
        use_hflip=True,
        use_rot=False,
        p_empty_prompt=0.0,
        return_file_name=False,
    ):
        super(PairedDehazeDataset, self).__init__()
        
        self.lq_dir = lq_dir
        self.hq_dir = hq_dir
        self.file_meta = file_meta
        self.image_files = self._load_file_meta(file_meta)
        self.file_backend = instantiate_from_config(file_backend_cfg)
        
        self.out_size = out_size
        self.hq_out_size = hq_out_size if hq_out_size is not None else out_size
        self.crop_type = crop_type
        assert self.crop_type in ["none", "center", "random"]

        self.use_hflip = use_hflip
        self.use_rot = use_rot
        self.p_empty_prompt = p_empty_prompt
        self.return_file_name = return_file_name

    def _load_file_meta(self, file_meta) -> List[Dict[str, str]]:
        """加载文件列表，返回 (lq_path, hq_path) 对"""
        from HYPIR.dataset.utils import load_file_meta
        
        files = load_file_meta(file_meta)
        # 将 image_path 转换为 lq 和 hq 路径对
        paired_files = []
        for f in files:
            image_path = f["image_path"]
            # 获取文件名
            filename = os.path.basename(image_path)
            # 构建 lq 和 hq 完整路径
            lq_path = os.path.join(self.lq_dir, filename)
            hq_path = os.path.join(self.hq_dir, filename)
            paired_files.append({
                "lq_path": lq_path,
                "hq_path": hq_path,
                "prompt": f.get("prompt", "")
            })
        return paired_files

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

        image = np.array(image)
        return image

    def crop_or_resize_to_size(self, img: np.ndarray, target_size: int) -> np.ndarray:
        """将图像裁剪或缩放到目标尺寸"""
        h, w = img.shape[:2]
        
        if h == target_size and w == target_size:
            return img
        
        # 如果图像大于目标尺寸，进行裁剪
        if h > target_size or w > target_size:
            if self.crop_type == "center":
                img = center_crop_arr(Image.fromarray(img), target_size)
            elif self.crop_type == "random":
                img = random_crop_arr(Image.fromarray(img), target_size, min_crop_frac=0.7)
            else:
                # crop_type == "none", 强制缩放
                img = np.array(Image.fromarray(img).resize((target_size, target_size), Image.BICUBIC))
        else:
            # 如果图像小于目标尺寸，缩放到目标尺寸
            img = np.array(Image.fromarray(img).resize((target_size, target_size), Image.BICUBIC))
        
        return img

    @torch.no_grad()
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # 加载配对的 LQ 和 HQ 图像
        img_lq = None
        img_hq = None
        
        while img_lq is None or img_hq is None:
            image_file = self.image_files[index]
            lq_path = image_file["lq_path"]
            hq_path = image_file["hq_path"]
            prompt = image_file["prompt"]
            
            img_lq = self.load_image(lq_path)
            img_hq = self.load_image(hq_path)
            
            if img_lq is None or img_hq is None:
                print(f"failed to load pair, try another image")
                index = random.randint(0, len(self) - 1)

        # 对图像进行裁剪/缩放到统一尺寸
        img_hq = self.crop_or_resize_to_size(img_hq, self.hq_out_size)
        img_lq = self.crop_or_resize_to_size(img_lq, self.out_size)
        
        # [0, 255] -> [0, 1], HWC to CHW, BGR to RGB
        img_hq = (img_hq[..., ::-1] / 255.0).astype(np.float32)
        img_lq = (img_lq[..., ::-1] / 255.0).astype(np.float32)
        
        if np.random.uniform() < self.p_empty_prompt:
            prompt = ""

        # 数据增强：翻转和旋转
        img_hq, img_lq = self._augment_pair(img_hq, img_lq)

        # 转换为 tensor
        img_hq = torch.from_numpy(img_hq.transpose(2, 0, 1)).float()
        img_lq = torch.from_numpy(img_lq.transpose(2, 0, 1)).float()

        data = {
            "hq": img_hq,
            "lq": img_lq,
            "txt": prompt,
        }
        
        if self.return_file_name:
            data["filename"] = os.path.basename(hq_path)
            
        return data

    def _augment_pair(self, img1, img2):
        """对图像对进行相同的增强"""
        hflip = self.use_hflip and random.random() < 0.5
        vflip = self.use_rot and random.random() < 0.5
        rot90 = self.use_rot and random.random() < 0.5

        def _augment(img):
            import cv2
            if hflip:
                img = cv2.flip(img, 1)
            if vflip:
                img = cv2.flip(img, 0)
            if rot90:
                img = img.transpose(1, 0, 2)
            return img

        return _augment(img1), _augment(img2)

    def __len__(self) -> int:
        return len(self.image_files)
