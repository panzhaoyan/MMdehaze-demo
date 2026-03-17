import math
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Basic blocks
# =========================================================

class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1,
                 padding: Optional[int] = None, groups: int = 8, act: bool = True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=True)
        self.norm = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, ch: int, out_ch: Optional[int] = None, kernel_size: int = 3, act: bool = True):
        super().__init__()
        if out_ch is None:
            out_ch = ch
        pad = kernel_size // 2
        self.dw = nn.Conv2d(ch, ch, kernel_size, padding=pad, groups=ch, bias=True)
        self.pw = nn.Conv2d(ch, out_ch, 1, bias=True)
        self.norm = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class FixedGaussianBlur(nn.Module):
    """
    Fixed depthwise Gaussian blur for stable low-frequency extraction.
    """
    def __init__(self, channels: int, kernel_size: int = 5, sigma: float = 1.0):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.channels = channels
        self.padding = kernel_size // 2

        ax = torch.arange(kernel_size).float() - kernel_size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()

        weight = kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, stride=1, padding=self.padding, groups=self.channels)


class LearnableScalar(nn.Module):
    """
    Residual scale initialized small for stable GAN training.
    """
    def __init__(self, init_value: float = 0.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init_value)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


# =========================================================
# Middle plugin
# =========================================================

class AtmosphericMiddlePlugin(nn.Module):
    """
    Physics-inspired middle plugin.

    Goals:
    1. estimate global atmosphere / veil bias
    2. estimate spatial haze-strength map
    3. apply bounded residual correction in feature space
    4. output middle condition for skip plugins
    """
    def __init__(
        self,
        channels: int,
        cond_dim: int = 64,
        hidden_ratio: float = 0.25,
        max_hidden: int = 256,
        residual_init: float = 0.0,
    ):
        super().__init__()
        hidden = min(max_hidden, max(32, int(channels * hidden_ratio)))

        # Shared projection
        self.in_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.GroupNorm(num_groups=min(8, hidden), num_channels=hidden),
            nn.SiLU(inplace=True),
        )

        # A-branch: global atmospheric bias estimation
        self.a_avg_proj = nn.Conv2d(hidden, hidden, 1, bias=True)
        self.a_max_proj = nn.Conv2d(hidden, hidden, 1, bias=True)
        self.a_fuse = nn.Sequential(
            DepthwiseSeparableConv(hidden * 2, hidden, 3, act=True),
            nn.Conv2d(hidden, hidden, 1, bias=True),
            nn.Sigmoid(),
        )

        # T-branch: spatial haze / transmission-like gate
        self.t_branch = nn.Sequential(
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
            nn.Conv2d(hidden, hidden, 1, bias=True),
            nn.Sigmoid(),
        )

        # correction projection
        self.corr_proj = nn.Sequential(
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
        )

        # middle cond export
        self.cond_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, cond_dim, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(cond_dim, cond_dim, 1, bias=True),
        )

        self.res_scale = LearnableScalar(residual_init)

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
    ):
        """
        x: middle feature [B, C, H, W]
        """
        feat = self.in_proj(x)  # [B, hidden, H, W]

        # ---- A-branch: global atmosphere bias
        avg_feat = F.adaptive_avg_pool2d(feat, 1)
        max_feat = F.adaptive_max_pool2d(feat, 1)
        a_avg = self.a_avg_proj(avg_feat)
        a_max = self.a_max_proj(max_feat)
        a_global = torch.cat([a_avg.expand_as(feat), a_max.expand_as(feat)], dim=1)
        a_map = self.a_fuse(a_global)  # [B, hidden, H, W], in [0,1]

        # ---- T-branch: spatial haze density gate
        t_map = self.t_branch(feat)    # [B, hidden, H, W], in [0,1]

        # ---- bounded feature correction
        # heavy haze => stronger correction by (1 - t_map)
        corrected_hidden = (feat - a_map) * (1.0 - t_map)
        delta = self.corr_proj(corrected_hidden)
        x_out = x + self.res_scale(delta)

        # ---- export cond
        cond = self.cond_head(feat).flatten(1)  # [B, cond_dim]

        if not return_dict:
            return x_out, cond

        return {
            "x": x_out,
            "cond": cond,
            "a_map": a_map,
            "t_map": t_map,
        }


# =========================================================
# Skip plugin
# =========================================================

class CondToAffine(nn.Module):
    """
    Convert middle cond vector to per-channel affine bias/gain.
    """
    def __init__(self, cond_dim: int, out_ch: int, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(32, min(256, cond_dim * 2))
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, out_ch * 2),
        )

    def forward(self, cond: torch.Tensor):
        affine = self.net(cond)
        gamma, beta = torch.chunk(affine, 2, dim=1)
        return gamma, beta


class VeilAwareSkipPlugin(nn.Module):
    """
    Skip purifier designed for BRISQUE-friendly restoration.

    Main idea:
    - decompose skip into low/high
    - suppress low-frequency veil conservatively
    - preserve reliable detail
    - modulate with decoder feat + optional middle cond
    """
    def __init__(
        self,
        skip_ch: int,
        dec_ch: int,
        cond_dim: Optional[int] = 64,
        mix_ratio: float = 0.25,
        max_mix_ch: int = 128,
        blur_kernel: int = 5,
        blur_sigma: float = 1.0,
        residual_init: float = 0.0,
        use_middle_cond: bool = True,
    ):
        super().__init__()
        mix_ch = min(max_mix_ch, max(32, int(skip_ch * mix_ratio)))
        self.use_middle_cond = use_middle_cond and (cond_dim is not None)

        self.lowpass = FixedGaussianBlur(skip_ch, kernel_size=blur_kernel, sigma=blur_sigma)

        self.skip_proj = nn.Conv2d(skip_ch, mix_ch, 1, bias=True)
        self.dec_proj = nn.Conv2d(dec_ch, mix_ch, 1, bias=True)

        if self.use_middle_cond:
            self.cond_affine = CondToAffine(cond_dim, mix_ch)

        fusion_in = mix_ch * 4  # skip, dec, low, high
        self.fusion = nn.Sequential(
            ConvGNAct(fusion_in, mix_ch, 1),
            DepthwiseSeparableConv(mix_ch, mix_ch, 3, act=True),
            DepthwiseSeparableConv(mix_ch, mix_ch, 3, act=True),
        )

        # two gates:
        # g_veil: suppress low-frequency haze veil
        # g_keep: keep reliable high-frequency detail
        self.g_veil = nn.Sequential(
            nn.Conv2d(mix_ch, mix_ch, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mix_ch, skip_ch, 1, bias=True),
            nn.Sigmoid(),
        )
        self.g_keep = nn.Sequential(
            nn.Conv2d(mix_ch, mix_ch, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mix_ch, skip_ch, 1, bias=True),
            nn.Sigmoid(),
        )

        # conservative refine
        self.refine = nn.Sequential(
            ConvGNAct(skip_ch + mix_ch, mix_ch, 1),
            DepthwiseSeparableConv(mix_ch, mix_ch, 3, act=True),
            nn.Conv2d(mix_ch, skip_ch, 1, bias=True),
        )
        self.res_scale = LearnableScalar(residual_init)

    def forward(
        self,
        skip: torch.Tensor,
        dec: torch.Tensor,
        middle_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        """
        skip: encoder skip feature [B, C_s, H, W]
        dec: decoder feature [B, C_d, H, W]
        middle_cond: [B, cond_dim]
        """
        if dec.shape[-2:] != skip.shape[-2:]:
            dec = F.interpolate(dec, size=skip.shape[-2:], mode="bilinear", align_corners=False)

        low = self.lowpass(skip)
        high = skip - low

        s_m = self.skip_proj(skip)
        d_m = self.dec_proj(dec)
        l_m = self.skip_proj(low)
        h_m = self.skip_proj(high)

        fusion_in = torch.cat([s_m, d_m, l_m, h_m], dim=1)
        route = self.fusion(fusion_in)

        if self.use_middle_cond and (middle_cond is not None):
            gamma, beta = self.cond_affine(middle_cond)   # [B, mix_ch], [B, mix_ch]
            gamma = gamma[:, :, None, None]
            beta = beta[:, :, None, None]
            route = route * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * torch.tanh(beta)

        g_veil = self.g_veil(route)
        g_keep = self.g_keep(route)

        # conservative purification:
        # subtract low veil, retain high detail
        skip_clean = skip - g_veil * low + g_keep * high

        refine_in = torch.cat([skip_clean, route], dim=1)
        refine = self.refine(refine_in)
        out = skip_clean + self.res_scale(refine)

        if not return_dict:
            return out

        return {
            "out": out,
            "low": low,
            "high": high,
            "g_veil": g_veil,
            "g_keep": g_keep,
        }


# =========================================================
# Optional adapter: middle cond -> spatial map
# =========================================================

class MiddleCondToSpatialAdapter(nn.Module):
    """
    Optional: expand middle condition into a weak spatial prior for skip stages.
    Useful if you want stronger middle->skip coupling.
    """
    def __init__(self, cond_dim: int, out_ch: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(cond_dim, max(32, cond_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(max(32, cond_dim), out_ch),
        )

    def forward(self, cond: torch.Tensor, hw: List[int]) -> torch.Tensor:
        """
        cond: [B, cond_dim]
        return: [B, out_ch, H, W]
        """
        x = self.fc(cond)[:, :, None, None]
        x = x.expand(-1, -1, hw[0], hw[1])
        return x


# =========================================================
# Example wrappers / hook-style helpers
# =========================================================

class UNetPhysicsPluginPack(nn.Module):
    """
    A container that holds:
    - one middle plugin
    - several skip plugins

    This is NOT automatically injected into diffusers UNet internals.
    It is a clean pack for manual integration.
    """
    def __init__(
        self,
        middle_channels: int,
        skip_channels: List[int],
        decoder_channels: List[int],
        cond_dim: int = 64,
        use_middle_cond: bool = True,
    ):
        super().__init__()
        assert len(skip_channels) == len(decoder_channels)

        self.middle_plugin = AtmosphericMiddlePlugin(
            channels=middle_channels,
            cond_dim=cond_dim,
            hidden_ratio=0.25,
            max_hidden=256,
            residual_init=0.0,
        )

        self.skip_plugins = nn.ModuleList([
            VeilAwareSkipPlugin(
                skip_ch=s_ch,
                dec_ch=d_ch,
                cond_dim=cond_dim,
                mix_ratio=0.25,
                max_mix_ch=128,
                blur_kernel=5,
                blur_sigma=1.0,
                residual_init=0.0,
                use_middle_cond=use_middle_cond,
            )
            for s_ch, d_ch in zip(skip_channels, decoder_channels)
        ])

    def forward_middle(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.middle_plugin(x, return_dict=True)

    def forward_skip(
        self,
        idx: int,
        skip: torch.Tensor,
        dec: torch.Tensor,
        middle_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        return self.skip_plugins[idx](skip, dec, middle_cond=middle_cond, return_dict=return_dict)