import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Basic blocks
# =========================================================

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: Optional[int] = None, groups: int = 8):
        super().__init__()
        if p is None:
            p = k // 2
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=True),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, expansion: float = 1.0):
        super().__init__()
        hidden = int(channels * expansion)
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=channels, bias=True
        )
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        return x


# =========================================================
# V5 Middle Plugin
# =========================================================

class MiddlePluginV5(nn.Module):
    """
    Lightweight middle plugin for V5 skip routing.

    Role:
        - extract global degradation condition (cond_vec)
        - extract coarse spatial degradation map (cond_map)
        - optionally apply a very weak residual calibration
        - DO NOT serve as a heavy restoration module

    Inputs:
        x: middle hidden feature, shape [B, C, H, W]

    Outputs:
        out: calibrated middle feature, same shape as x

    Side effects:
        self.last_cond_vec: [B, cond_dim, 1, 1]
        self.last_cond_map: [B, cond_dim, H, W]
    """
    def __init__(
        self,
        channels: int = 1280,
        cond_dim: int = 128,
        bottleneck_ratio: float = 0.25,
        max_bottleneck: int = 256,
        use_residual_calibration: bool = True,
        init_res_scale: float = 0.05,
    ):
        super().__init__()

        self.channels = channels
        self.cond_dim = cond_dim
        self.use_residual_calibration = use_residual_calibration

        bottleneck = min(max_bottleneck, max(64, int(channels * bottleneck_ratio)))
        self.bottleneck = bottleneck

        # pre-encoding: just enough to summarize the middle state
        self.pre = nn.Sequential(
            LayerNorm2d(channels),
            nn.Conv2d(channels, bottleneck, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(bottleneck, kernel_size=3, expansion=1.5),
            nn.SiLU(inplace=True),
        )

        # global condition branch
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_head = nn.Sequential(
            nn.Conv2d(bottleneck, bottleneck, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(bottleneck, cond_dim, kernel_size=1, bias=True),
        )

        # spatial condition branch
        self.spatial_head = nn.Sequential(
            nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(bottleneck, cond_dim, kernel_size=1, bias=True),
        )

        # optional tiny calibration branch
        if use_residual_calibration:
            self.calib = nn.Sequential(
                nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(bottleneck, channels, kernel_size=1, bias=True),
            )
            self.res_scale = nn.Parameter(torch.tensor(init_res_scale, dtype=torch.float32))
        else:
            self.calib = None
            self.register_parameter("res_scale", None)

        # buffers for skip router
        self.last_cond_vec = None
        self.last_cond_map = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pre(x)

        cond_vec = self.global_head(self.global_pool(feat))   # [B, cond_dim, 1, 1]
        cond_map = self.spatial_head(feat)                    # [B, cond_dim, H, W]

        self.last_cond_vec = cond_vec
        self.last_cond_map = cond_map

        if self.use_residual_calibration:
            delta = self.calib(feat)
            out = x + self.res_scale * delta
        else:
            out = x

        return out


# =========================================================
# Attach helper
# =========================================================

def attach_middle_plugin_v5(
    unet,
    channels: int = 1280,
    cond_dim: int = 128,
    bottleneck_ratio: float = 0.25,
    max_bottleneck: int = 256,
    use_residual_calibration: bool = True,
    init_res_scale: float = 0.05,
):
    """
    Attach MiddlePluginV5 after unet.mid_block.forward().

    After attachment:
        unet.middle_plugin_v5
        unet.middle_plugin_v5.last_cond_vec
        unet.middle_plugin_v5.last_cond_map
    """
    middle_plugin = MiddlePluginV5(
        channels=channels,
        cond_dim=cond_dim,
        bottleneck_ratio=bottleneck_ratio,
        max_bottleneck=max_bottleneck,
        use_residual_calibration=use_residual_calibration,
        init_res_scale=init_res_scale,
    )
    unet.middle_plugin_v5 = middle_plugin

    original_mid_forward = unet.mid_block.forward

    def mid_forward_with_plugin(self, hidden_states, *args, **kwargs):
        x = original_mid_forward(hidden_states, *args, **kwargs)
        x = self._parent_unet.middle_plugin_v5(x)
        return x

    unet.mid_block._parent_unet = unet
    unet.mid_block.forward = types.MethodType(mid_forward_with_plugin, unet.mid_block)
    return unet


# =========================================================
# Backward-compatible alias
# =========================================================

def attach_middle_plugin(unet, channels: int = 1280, cond_dim: int = 128):
    return attach_middle_plugin_v5(
        unet,
        channels=channels,
        cond_dim=cond_dim,
        bottleneck_ratio=0.25,
        max_bottleneck=256,
        use_residual_calibration=True,
        init_res_scale=0.05,
    )