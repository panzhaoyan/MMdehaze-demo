#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path

import torch.hub


DEFAULT_PRETRAIN_ROOT = Path("/data1/zypan/MMdehaze/test_dir/pretrain_model")


def configure_model_cache(root: str | Path = DEFAULT_PRETRAIN_ROOT) -> Path:
    root = Path(root)
    torch_home = root / "torch"
    torch_hub = torch_home / "hub"
    hf_home = root / "huggingface"
    transformers_cache = hf_home / "transformers"
    hub_cache = hf_home / "hub"
    xdg_cache = root / "xdg_cache"
    timm_cache = root / "timm"
    pyiqa_cache = torch_hub / "pyiqa"

    for path in [root, torch_home, torch_hub, hf_home, transformers_cache, hub_cache, xdg_cache, timm_cache, pyiqa_cache]:
        path.mkdir(parents=True, exist_ok=True)

    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(transformers_cache)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache)
    os.environ["TIMM_HOME"] = str(timm_cache)
    torch.hub.set_dir(str(torch_hub))

    return root
