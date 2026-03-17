import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import importlib.util
from pathlib import Path


def _load_skip_middle_module():
    file_path = Path(__file__).with_name("skip&middle.py")
    spec = importlib.util.spec_from_file_location("hypir_middle_skip_decoder_v1_skip_middle", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SKIP_MIDDLE_MOD = _load_skip_middle_module()
ConvGNAct = _SKIP_MIDDLE_MOD.ConvGNAct
DepthwiseSeparableConv = _SKIP_MIDDLE_MOD.DepthwiseSeparableConv
FixedGaussianBlur = _SKIP_MIDDLE_MOD.FixedGaussianBlur
LearnableScalar = _SKIP_MIDDLE_MOD.LearnableScalar
CondToAffine = _SKIP_MIDDLE_MOD.CondToAffine


class NaturalnessCalibrationHead(nn.Module):
    """
    Lightweight decoder-side naturalness calibration head.

    Purpose:
    - suppress pseudo texture in flat regions
    - reduce halo / over-sharpening
    - preserve reliable edges
    - slightly calibrate global color / contrast
    - improve BRISQUE-friendly naturalness

    Recommended insertion:
    final decoder feature -> NCH -> norm/out_conv
    """
    def __init__(
        self,
        channels: int,
        cond_dim: Optional[int] = 64,
        hidden_ratio: float = 0.25,
        max_hidden: int = 128,
        blur_kernel: int = 5,
        blur_sigma: float = 1.0,
        residual_init: float = 0.0,
        use_middle_cond: bool = True,
    ):
        super().__init__()
        hidden = min(max_hidden, max(32, int(channels * hidden_ratio)))
        self.use_middle_cond = use_middle_cond and (cond_dim is not None)

        self.lowpass = FixedGaussianBlur(channels, kernel_size=blur_kernel, sigma=blur_sigma)

        # shared projection
        self.in_proj = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1, bias=True),   # x, low, high
            nn.GroupNorm(num_groups=min(8, hidden), num_channels=hidden),
            nn.SiLU(inplace=True),
        )

        # local route
        self.route = nn.Sequential(
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
        )

        # flat-region suppression map
        self.flat_gate = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # edge preservation map
        self.edge_gate = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # global affine for weak color / contrast calibration
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.affine_head = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels * 2, 1, bias=True),
        )

        if self.use_middle_cond:
            self.cond_affine = CondToAffine(cond_dim, hidden)

        # residual prediction
        self.delta_head = nn.Sequential(
            ConvGNAct(hidden + channels, hidden, 1),
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )

        self.res_scale = LearnableScalar(residual_init)

    def forward(
        self,
        x: torch.Tensor,
        middle_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        """
        x: final decoder feature [B, C, H, W]
        """
        low = self.lowpass(x)
        high = x - low

        feat = torch.cat([x, low, high], dim=1)
        feat = self.in_proj(feat)
        feat = self.route(feat)

        if self.use_middle_cond and (middle_cond is not None):
            gamma, beta = self.cond_affine(middle_cond)  # [B, hidden]
            gamma = gamma[:, :, None, None]
            beta = beta[:, :, None, None]
            feat = feat * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * torch.tanh(beta)

        g_flat = self.flat_gate(feat)   # flat region correction strength
        g_edge = self.edge_gate(feat)   # edge preservation strength

        # weak global affine
        affine = self.affine_head(self.global_pool(x))
        gamma_c, beta_c = torch.chunk(affine, 2, dim=1)
        gamma_c = 0.05 * torch.tanh(gamma_c)
        beta_c = 0.05 * torch.tanh(beta_c)
        x_affine = x * (1.0 + gamma_c) + beta_c

        # correction:
        # - stronger on low-frequency / flat artifacts
        # - weaker on reliable edges
        corrected_low = - g_flat * low
        protected_high = 0.25 * g_edge * high

        delta_in = torch.cat([feat, x_affine + corrected_low + protected_high], dim=1)
        delta = self.delta_head(delta_in)

        out = x_affine + self.res_scale(delta)

        if not return_dict:
            return out

        return {
            "out": out,
            "low": low,
            "high": high,
            "g_flat": g_flat,
            "g_edge": g_edge,
            "x_affine": x_affine,
        }
