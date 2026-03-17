from typing import Optional, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Basic blocks
# =========================================================

class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 8,
        act: bool = True,
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=True)
        self.norm = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    def __init__(
        self,
        ch: int,
        out_ch: Optional[int] = None,
        kernel_size: int = 3,
        act: bool = True,
    ):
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

        self.corr_proj = nn.Sequential(
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
        )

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
        feat = self.in_proj(x)

        avg_feat = F.adaptive_avg_pool2d(feat, 1)
        max_feat = F.adaptive_max_pool2d(feat, 1)
        a_avg = self.a_avg_proj(avg_feat)
        a_max = self.a_max_proj(max_feat)
        a_global = torch.cat([a_avg.expand_as(feat), a_max.expand_as(feat)], dim=1)
        a_map = self.a_fuse(a_global)

        t_map = self.t_branch(feat)

        corrected_hidden = (feat - a_map) * (1.0 - t_map)
        delta = self.corr_proj(corrected_hidden)
        x_out = x + self.res_scale(delta)

        cond = self.cond_head(feat).flatten(1)

        if not return_dict:
            return x_out, cond

        return {
            "x": x_out,
            "cond": cond,
            "a_map": a_map,
            "t_map": t_map,
        }


# =========================================================
# Condition helpers
# =========================================================

class CondToAffine(nn.Module):
    """
    Convert condition vector to per-channel affine gain/bias.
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


class JointCondFusion(nn.Module):
    """
    Fuse image-side middle condition and text-side global condition
    into one joint control vector.

    This is intentionally lightweight:
    - no cross-attention
    - weak global control
    - suitable for BRISQUE-oriented plugin modulation
    """
    def __init__(
        self,
        middle_dim: int,
        text_dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(64, min(256, out_dim * 2))

        self.middle_dim = middle_dim
        self.text_dim = text_dim

        self.middle_proj = nn.Sequential(
            nn.Linear(middle_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        middle_cond: Optional[torch.Tensor],
        text_cond: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if middle_cond is None and text_cond is None:
            return None

        if middle_cond is None:
            assert text_cond is not None
            b = text_cond.shape[0]
            middle_cond = torch.zeros(
                b, self.middle_dim,
                device=text_cond.device,
                dtype=text_cond.dtype,
            )

        if text_cond is None:
            assert middle_cond is not None
            b = middle_cond.shape[0]
            text_cond = torch.zeros(
                b, self.text_dim,
                device=middle_cond.device,
                dtype=middle_cond.dtype,
            )

        m = self.middle_proj(middle_cond)
        t = self.text_proj(text_cond)
        return self.fuse(torch.cat([m, t], dim=1))


# =========================================================
# Skip plugin
# =========================================================

class VeilAwareSkipPlugin(nn.Module):
    """
    Skip purifier designed for BRISQUE-friendly restoration.

    Main idea:
    - decompose skip into low/high
    - suppress low-frequency veil conservatively
    - preserve reliable detail
    - modulate with decoder feat + optional joint cond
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
        use_cond: bool = True,
        veil_gain: float = 1.15,
        keep_gain: float = 0.45,
    ):
        super().__init__()
        mix_ch = min(max_mix_ch, max(32, int(skip_ch * mix_ratio)))
        self.use_cond = use_cond and (cond_dim is not None)
        self.veil_gain = veil_gain
        self.keep_gain = keep_gain

        self.lowpass = FixedGaussianBlur(skip_ch, kernel_size=blur_kernel, sigma=blur_sigma)

        self.skip_proj = nn.Conv2d(skip_ch, mix_ch, 1, bias=True)
        self.dec_proj = nn.Conv2d(dec_ch, mix_ch, 1, bias=True)

        if self.use_cond:
            self.cond_affine = CondToAffine(cond_dim, mix_ch)

        fusion_in = mix_ch * 4  # skip, dec, low, high
        self.fusion = nn.Sequential(
            ConvGNAct(fusion_in, mix_ch, 1),
            DepthwiseSeparableConv(mix_ch, mix_ch, 3, act=True),
            DepthwiseSeparableConv(mix_ch, mix_ch, 3, act=True),
        )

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
        joint_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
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

        if self.use_cond and (joint_cond is not None):
            gamma, beta = self.cond_affine(joint_cond)
            gamma = gamma[:, :, None, None]
            beta = beta[:, :, None, None]
            route = route * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * torch.tanh(beta)

        g_veil = self.g_veil(route)
        g_keep = self.g_keep(route)

        veil_strength = torch.clamp(self.veil_gain * g_veil, 0.0, 1.25)
        keep_strength = torch.clamp(self.keep_gain * g_keep, 0.0, 0.60)

        # more aggressive on low-frequency veil
        # more conservative on high-frequency preservation
        skip_clean = skip - veil_strength * low + keep_strength * high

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
            "veil_strength": veil_strength,
            "keep_strength": keep_strength,
        }


# =========================================================
# Decoder-side naturalness head
# =========================================================

class NaturalnessCalibrationHead(nn.Module):
    """
    Lightweight decoder-side naturalness calibration head.

    Purpose:
    - suppress pseudo texture in flat regions
    - reduce halo / over-sharpening
    - preserve reliable edges
    - slightly calibrate global color / contrast
    - improve BRISQUE-friendly naturalness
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
        use_cond: bool = True,
    ):
        super().__init__()
        hidden = min(max_hidden, max(32, int(channels * hidden_ratio)))
        self.use_cond = use_cond and (cond_dim is not None)

        self.lowpass = FixedGaussianBlur(channels, kernel_size=blur_kernel, sigma=blur_sigma)

        self.in_proj = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1, bias=True),  # x, low, high
            nn.GroupNorm(num_groups=min(8, hidden), num_channels=hidden),
            nn.SiLU(inplace=True),
        )

        self.route = nn.Sequential(
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
        )

        if self.use_cond:
            self.cond_affine = CondToAffine(cond_dim, hidden)

        self.flat_gate = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        self.edge_gate = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        self.affine_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels * 2, 1, bias=True),
        )

        self.delta_head = nn.Sequential(
            ConvGNAct(hidden + channels, hidden, 1),
            DepthwiseSeparableConv(hidden, hidden, 3, act=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )

        self.res_scale = LearnableScalar(residual_init)

    def forward(
        self,
        x: torch.Tensor,
        joint_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        low = self.lowpass(x)
        high = x - low

        feat = torch.cat([x, low, high], dim=1)
        feat = self.in_proj(feat)
        feat = self.route(feat)

        if self.use_cond and (joint_cond is not None):
            gamma, beta = self.cond_affine(joint_cond)
            gamma = gamma[:, :, None, None]
            beta = beta[:, :, None, None]
            feat = feat * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * torch.tanh(beta)

        g_flat = self.flat_gate(feat)
        g_edge = self.edge_gate(feat)

        affine = self.affine_head(x)
        gamma_c, beta_c = torch.chunk(affine, 2, dim=1)
        gamma_c = 0.05 * torch.tanh(gamma_c)
        beta_c = 0.05 * torch.tanh(beta_c)
        x_affine = x * (1.0 + gamma_c) + beta_c

        corrected_low = - g_flat * low
        protected_high = 0.25 * g_edge * high

        delta_in = torch.cat([feat, x_affine + corrected_low + protected_high], dim=1)
        delta = self.delta_head(delta_in)
        out = x_affine + self.res_scale(delta)

        if not return_dict:
            return out

        return {
            "out": out,
            "g_flat": g_flat,
            "g_edge": g_edge,
            "low": low,
            "high": high,
            "x_affine": x_affine,
        }


# =========================================================
# Optional adapter
# =========================================================

class MiddleCondToSpatialAdapter(nn.Module):
    """
    Optional: expand condition into a weak spatial prior.
    """
    def __init__(self, cond_dim: int, out_ch: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(cond_dim, max(32, cond_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(max(32, cond_dim), out_ch),
        )

    def forward(self, cond: torch.Tensor, hw: List[int]) -> torch.Tensor:
        x = self.fc(cond)[:, :, None, None]
        x = x.expand(-1, -1, hw[0], hw[1])
        return x


# =========================================================
# Pack
# =========================================================

class UNetPhysicsPluginPack(nn.Module):
    """
    Joint-conditioned plugin pack:
    - middle plugin produces image-side middle_cond
    - text_cond comes from text encoder pooled embedding
    - joint_cond = fuse(middle_cond, text_cond)
    - skip plugins + naturalness head consume joint_cond
    """
    def __init__(
        self,
        middle_channels: int,
        skip_channels: List[int],
        decoder_channels: List[int],
        cond_dim: int = 64,
        text_dim: Optional[int] = None,
        final_decoder_channels: Optional[int] = None,
        use_cond: bool = True,
        use_naturalness_head: bool = True,
        skip_veil_gain: float = 1.15,
        skip_keep_gain: float = 0.45,
    ):
        super().__init__()
        assert len(skip_channels) == len(decoder_channels)

        self.cond_dim = cond_dim
        self.text_dim = text_dim
        self.use_cond = use_cond
        self.use_naturalness_head = use_naturalness_head

        self.middle_plugin = AtmosphericMiddlePlugin(
            channels=middle_channels,
            cond_dim=cond_dim,
            hidden_ratio=0.25,
            max_hidden=256,
            residual_init=0.0,
        )

        if text_dim is not None:
            self.cond_fusion = JointCondFusion(
                middle_dim=cond_dim,
                text_dim=text_dim,
                out_dim=cond_dim,
            )
        else:
            self.cond_fusion = None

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
                use_cond=use_cond,
                veil_gain=skip_veil_gain,
                keep_gain=skip_keep_gain,
            )
            for s_ch, d_ch in zip(skip_channels, decoder_channels)
        ])

        if use_naturalness_head and (final_decoder_channels is not None):
            self.naturalness_head = NaturalnessCalibrationHead(
                channels=final_decoder_channels,
                cond_dim=cond_dim,
                hidden_ratio=0.25,
                max_hidden=128,
                blur_kernel=5,
                blur_sigma=1.0,
                residual_init=0.0,
                use_cond=use_cond,
            )
        else:
            self.naturalness_head = None

    def fuse_cond(
        self,
        middle_cond: Optional[torch.Tensor],
        text_cond: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.cond_fusion is None:
            return middle_cond
        return self.cond_fusion(middle_cond, text_cond)

    def forward_middle(
        self,
        x: torch.Tensor,
        text_cond: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = self.middle_plugin(x, return_dict=True)
        out["joint_cond"] = self.fuse_cond(out["cond"], text_cond)
        return out

    def forward_skip(
        self,
        idx: int,
        skip: torch.Tensor,
        dec: torch.Tensor,
        joint_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        return self.skip_plugins[idx](
            skip,
            dec,
            joint_cond=joint_cond,
            return_dict=return_dict,
        )

    def forward_naturalness(
        self,
        x: torch.Tensor,
        joint_cond: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        if self.naturalness_head is None:
            return x if not return_dict else {"out": x}
        return self.naturalness_head(
            x,
            joint_cond=joint_cond,
            return_dict=return_dict,
        )


# =========================================================
# Helper
# =========================================================

def mean_pool_text_cond(encoder_hidden_states: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """
    Simple text condition pooling helper.

    Args:
        encoder_hidden_states: [B, T, C] or None

    Returns:
        text_cond: [B, C] or None
    """
    if encoder_hidden_states is None:
        return None
    if encoder_hidden_states.ndim != 3:
        raise ValueError(
            f"encoder_hidden_states must be [B, T, C], got shape {encoder_hidden_states.shape}"
        )
    return encoder_hidden_states.mean(dim=1)