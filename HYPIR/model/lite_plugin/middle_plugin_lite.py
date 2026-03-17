import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedAvgBlur(nn.Module):
    """
    Fixed lightweight smoother.
    Used for robust local low-pass extraction.
    """
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        assert kernel_size % 2 == 1
        self.channels = channels
        self.padding = kernel_size // 2

        kernel = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size * kernel_size)
        weight = kernel.repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, stride=1, padding=self.padding, groups=self.channels)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch, bias=bias)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.pw(self.dw(x))


class ResidualExpert(nn.Module):
    """
    Stronger than TinyResidualAdapter, but still lightweight.
    Zero-init last layer for stable warmup.
    """
    def __init__(self, channels: int, ratio: int = 2, use_gn: bool = False):
        super().__init__()
        hidden = max(channels // ratio, 48)

        def norm_layer(ch):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn

        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=bias_flag),
            norm_layer(hidden),
            nn.SiLU(inplace=True),

            DepthwiseSeparableConv(hidden, hidden, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(hidden),
            nn.SiLU(inplace=True),

            DepthwiseSeparableConv(hidden, hidden, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

        nn.init.zeros_(self.block[-1].weight)
        if self.block[-1].bias is not None:
            nn.init.zeros_(self.block[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DemoMiddleV3(nn.Module):
    """
    DemoMiddleV3
    -------------
    Unified middle plugin for diffusion U-Net bottleneck.

    Main ideas:
    1) single global routing trunk
    2) dual residual experts (clean/detail), no pair-softmax competition
    3) low-rank channel-aware spatial modulation via basis decomposition
    4) RMS-aware residual scaling instead of hard clamp / fallback chains
    5) compact condition vector for downstream skip modules

    Returns:
        x_out: [B, C, H, W]
        cond:  [B, cond_dim, 1, 1]
        aux:   dict
    """
    def __init__(
        self,
        channels: int,
        cond_dim: int = 32,
        route_hidden_cap: int = 128,
        spatial_hidden_cap: int = 64,
        expert_ratio: int = 2,
        num_bases: int = 8,
        use_gn: bool = False,
        alpha_init: float = 0.08,
        spatial_amp: float = 0.25,
        max_alpha: float = 0.25,
        basis_smooth_kernel: int = 3,
    ):
        super().__init__()

        self.channels = channels
        self.num_bases = num_bases
        self.spatial_amp = spatial_amp
        self.max_alpha = max_alpha

        route_hidden = min(max(channels // 4, 32), route_hidden_cap)
        spatial_hidden = min(max(channels // 4, 24), spatial_hidden_cap)

        def norm_layer(ch):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn

        # -------------------------------------------------
        # 1) robust global degradation descriptor
        # avg / std / normalized high-frequency activity
        # -------------------------------------------------
        self.lp = FixedAvgBlur(channels, kernel_size=3)

        stat_dim = channels * 3
        self.route_encoder = nn.Sequential(
            nn.Conv2d(stat_dim, route_hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(route_hidden, route_hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )

        # global per-channel gains
        self.clean_gain_head = nn.Conv2d(route_hidden, channels, kernel_size=1, bias=True)
        self.detail_gain_head = nn.Conv2d(route_hidden, channels, kernel_size=1, bias=True)
        self.gate_head = nn.Conv2d(route_hidden, channels, kernel_size=1, bias=True)

        # low-rank channel mixers for spatial modulation
        self.clean_basis_mix = nn.Conv2d(route_hidden, channels * num_bases, kernel_size=1, bias=True)
        self.detail_basis_mix = nn.Conv2d(route_hidden, channels * num_bases, kernel_size=1, bias=True)
        self.gate_basis_mix = nn.Conv2d(route_hidden, channels * num_bases, kernel_size=1, bias=True)

        # -------------------------------------------------
        # 2) spatial basis extractor
        # -------------------------------------------------
        self.spatial_reduce = nn.Sequential(
            nn.Conv2d(channels, spatial_hidden, kernel_size=1, bias=bias_flag),
            norm_layer(spatial_hidden),
            nn.SiLU(inplace=True),
        )

        self.basis_head = nn.Sequential(
            DepthwiseSeparableConv(spatial_hidden, spatial_hidden, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(spatial_hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(spatial_hidden, num_bases, kernel_size=3, padding=1, bias=True),
        )

        self.basis_smooth = FixedAvgBlur(num_bases, kernel_size=basis_smooth_kernel)

        # -------------------------------------------------
        # 3) dual experts
        # -------------------------------------------------
        self.clean_expert = ResidualExpert(channels, ratio=expert_ratio, use_gn=use_gn)
        self.detail_expert = ResidualExpert(channels, ratio=expert_ratio, use_gn=use_gn)

        # -------------------------------------------------
        # 4) compact cond head
        # route_feat + basis activity + expert response summary
        # -------------------------------------------------
        cond_in_dim = route_hidden + num_bases + 2
        self.cond_head = nn.Sequential(
            nn.Conv2d(cond_in_dim, route_hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(route_hidden, cond_dim, kernel_size=1, bias=True),
        )

        # -------------------------------------------------
        # 5) residual strength
        # -------------------------------------------------
        alpha0 = alpha_init / max(max_alpha, 1e-6)
        alpha0 = min(max(alpha0, 1e-4), 1 - 1e-4)
        alpha_raw = torch.log(torch.tensor(alpha0 / (1 - alpha0)))
        self.alpha_raw = nn.Parameter(alpha_raw.view(1, 1, 1, 1).repeat(1, channels, 1, 1))

        # stable initialization: start near neutral routing
        self._init_heads()

    def _init_heads(self):
        # start close to no-op / mild routing
        for m in [
            self.clean_gain_head,
            self.detail_gain_head,
            self.gate_head,
            self.clean_basis_mix,
            self.detail_basis_mix,
            self.gate_basis_mix,
            self.basis_head[-1],
            self.cond_head[-1],
        ]:
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _spatial_std(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = ((x - mean) ** 2).mean(dim=(2, 3), keepdim=True)
        return torch.sqrt(var + 1e-6)

    def _norm_highfreq_activity(self, x: torch.Tensor) -> torch.Tensor:
        """
        More robust than raw |x - avgpool(x)|.
        Normalize high-frequency magnitude by local overall response scale.
        """
        x_lp = self.lp(x)
        x_hp = x - x_lp
        hp = F.adaptive_avg_pool2d(torch.abs(x_hp), 1)
        base = F.adaptive_avg_pool2d(torch.abs(x), 1)
        return hp / (base + 1e-4)

    def _basis_to_channel_map(self, basis: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        """
        basis: [B, K, H, W]
        mix:   [B, C*K, 1, 1]
        return [B, C, H, W]
        """
        B, K, H, W = basis.shape
        mix = mix.view(B, self.channels, K)              # [B, C, K]
        out = torch.einsum("bkhw,bck->bchw", basis, mix) # [B, C, H, W]
        return out

    def _bounded_gain(self, raw: torch.Tensor) -> torch.Tensor:
        """
        Map to [0, 1].
        """
        return 0.5 * (torch.tanh(raw) + 1.0)

    def _bounded_mod(self, raw_map: torch.Tensor) -> torch.Tensor:
        """
        Spatial multiplicative modulation around 1.
        """
        return 1.0 + self.spatial_amp * torch.tanh(raw_map)

    def _rms_safe_scale(self, delta: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Softer than hard clamp.
        If delta RMS is too large relative to ref RMS, downscale it.
        """
        delta_rms = torch.sqrt((delta ** 2).mean(dim=(2, 3), keepdim=True) + 1e-6)
        ref_rms = torch.sqrt((ref ** 2).mean(dim=(2, 3), keepdim=True) + 1e-6)
        scale = ref_rms / (ref_rms + delta_rms)
        return delta * scale

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            x_out: [B, C, H, W]
            cond:  [B, cond_dim, 1, 1]
            aux:   dict
        """
        B, C, H, W = x.shape

        # -------------------------------------------------
        # 1) global routing feature
        # -------------------------------------------------
        g_avg = F.adaptive_avg_pool2d(x, 1)
        g_std = self._spatial_std(x)
        g_hp = self._norm_highfreq_activity(x)
        g = torch.cat([g_avg, g_std, g_hp], dim=1)  # [B, 3C, 1, 1]

        route_feat = self.route_encoder(g)          # [B, Rh, 1, 1]

        # global gains (no pair-softmax)
        clean_gain_g = self._bounded_gain(self.clean_gain_head(route_feat))   # [B, C, 1, 1]
        detail_gain_g = self._bounded_gain(self.detail_gain_head(route_feat)) # [B, C, 1, 1]
        gate_g = self._bounded_gain(self.gate_head(route_feat))               # [B, C, 1, 1]

        # -------------------------------------------------
        # 2) low-rank channel-aware spatial modulation
        # -------------------------------------------------
        spatial_feat = self.spatial_reduce(x)                 # [B, Sh, H, W]
        basis = self.basis_head(spatial_feat)                 # [B, K, H, W]
        basis = self.basis_smooth(basis)
        basis = torch.tanh(basis)                             # bounded basis

        clean_mod_map = self._basis_to_channel_map(basis, self.clean_basis_mix(route_feat))
        detail_mod_map = self._basis_to_channel_map(basis, self.detail_basis_mix(route_feat))
        gate_mod_map = self._basis_to_channel_map(basis, self.gate_basis_mix(route_feat))

        clean_mod = self._bounded_mod(clean_mod_map)          # [B, C, H, W]
        detail_mod = self._bounded_mod(detail_mod_map)        # [B, C, H, W]
        gate_mod = self._bounded_mod(gate_mod_map)            # [B, C, H, W]

        # -------------------------------------------------
        # 3) dual residual experts
        # -------------------------------------------------
        delta_clean = self.clean_expert(x)                    # [B, C, H, W]
        delta_detail = self.detail_expert(x)                  # [B, C, H, W]

        # unified routing, no fallback chain
        delta = (
            clean_gain_g * clean_mod * delta_clean +
            detail_gain_g * detail_mod * delta_detail
        )

        gate = gate_g * gate_mod
        delta = gate * delta

        # safer residual scaling
        delta = self._rms_safe_scale(delta, x)

        # learnable residual strength
        alpha = self.max_alpha * torch.sigmoid(self.alpha_raw)   # [1, C, 1, 1]
        x_out = x + alpha * delta

        # -------------------------------------------------
        # 4) compact cond for skip modules
        # -------------------------------------------------
        basis_summary = F.adaptive_avg_pool2d(torch.abs(basis), 1)   # [B, K, 1, 1]

        delta_summary = torch.cat([
            F.adaptive_avg_pool2d(torch.abs(delta_clean).mean(dim=1, keepdim=True), 1),
            F.adaptive_avg_pool2d(torch.abs(delta_detail).mean(dim=1, keepdim=True), 1),
        ], dim=1)  # [B, 2, 1, 1]

        cond_in = torch.cat([route_feat, basis_summary, delta_summary], dim=1)
        cond = self.cond_head(cond_in)

        aux = {
            "route_feat": route_feat,
            "basis": basis,
            "clean_gain_g": clean_gain_g,
            "detail_gain_g": detail_gain_g,
            "gate_g": gate_g,
            "clean_mod": clean_mod,
            "detail_mod": detail_mod,
            "gate_mod": gate_mod,
            "delta_clean": delta_clean,
            "delta_detail": delta_detail,
            "delta": delta,
            "gate": gate,
            "alpha": alpha,
            "cond": cond,
        }
        return x_out, cond, aux


# Backward-compatible alias for existing import sites.
DemoMiddleV1 = DemoMiddleV3
