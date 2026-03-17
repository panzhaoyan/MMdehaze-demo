import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedDepthwisePrototype(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, sigma: float = 1.0):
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
        return F.conv2d(
            x,
            self.weight,
            stride=1,
            padding=self.padding,
            groups=self.channels
        )


class FixedMapSmoother(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        assert kernel_size % 2 == 1
        self.channels = channels
        self.padding = kernel_size // 2

        kernel = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size * kernel_size)
        weight = kernel.repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.weight,
            stride=1,
            padding=self.padding,
            groups=self.channels
        )


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1, bias: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_ch,
            bias=bias,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class LearnableResidualPrototype(nn.Module):
    """
    Tiny learnable correction on top of fixed low-pass prior.
    """
    def __init__(self, channels: int, kernel_size: int = 3, use_gn: bool = False):
        super().__init__()
        padding = kernel_size // 2

        def norm_layer(ch: int):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=bias_flag,
            ),
            norm_layer(channels),
            nn.SiLU(inplace=True),
        )

        nn.init.zeros_(self.block[0].weight)
        if self.block[0].bias is not None:
            nn.init.zeros_(self.block[0].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StableLatentDecomposer(nn.Module):
    """
    V2 still keeps the stable low/high decomposition,
    but downstream refinement will now use spatial cond maps.
    """
    def __init__(
        self,
        c_skip: int,
        use_gn: bool = False,
        small_kernel: int = 3,
        small_sigma: float = 0.8,
        large_kernel: int = 5,
        large_sigma: float = 1.2,
        adapt_kernel: int = 3,
        beta_adapt_init: float = 0.08,
    ):
        super().__init__()

        self.proto_fine = FixedDepthwisePrototype(c_skip, small_kernel, small_sigma)
        self.proto_coarse = FixedDepthwisePrototype(c_skip, large_kernel, large_sigma)
        self.proto_residual = LearnableResidualPrototype(c_skip, adapt_kernel, use_gn=use_gn)

        self.beta_adapt = nn.Parameter(torch.full((1, 1, 1, 1), beta_adapt_init))

    def forward(self, skip: torch.Tensor):
        low_base = 0.5 * (self.proto_fine(skip) + self.proto_coarse(skip))
        beta = self.beta_adapt.clamp(0.0, 0.20)
        low = low_base + beta * torch.tanh(self.proto_residual(skip))
        high = skip - low

        aux = {
            "low_base": low_base,
            "low": low,
            "high": high,
        }
        return low, high, aux


class CompressionAwareRouterLite(nn.Module):
    """
    Local route/conf estimator.
    """
    def __init__(
        self,
        c_skip: int,
        gate_ch: int,
        cal_ratio: int = 16,
        cal_cap: int = 64,
        use_gn: bool = False,
        smooth_kernel: int = 3,
    ):
        super().__init__()

        def norm_layer(ch: int):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn
        cal_ch = min(max(c_skip // cal_ratio, 16), cal_cap)

        self.spatial_trunk = nn.Sequential(
            DepthwiseSeparableConv(gate_ch + 2, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(gate_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )
        self.route_head = nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        self.conf_head = nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        self.smoother = FixedMapSmoother(1, kernel_size=smooth_kernel)

        self.channel_calibrator = nn.Sequential(
            nn.Conv2d(c_skip * 5, cal_ch, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(cal_ch, cal_ch, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.channel_gate_head = nn.Conv2d(cal_ch, c_skip * 2, kernel_size=1, bias=True)

    def _safe_map(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(x)
        x = self.smoother(x)
        return torch.clamp(x, 0.0, 1.0)

    def forward(
        self,
        route_feat: torch.Tensor,
        skip: torch.Tensor,
        dec_proj: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
    ):
        low_summary = low.abs().mean(dim=1, keepdim=True)
        high_summary = high.abs().mean(dim=1, keepdim=True)

        spatial_in = torch.cat([route_feat, low_summary, high_summary], dim=1)
        spatial_feat = self.spatial_trunk(spatial_in)

        route_spatial = self._safe_map(self.route_head(spatial_feat))
        conf_spatial = self._safe_map(self.conf_head(spatial_feat))

        diff = skip - dec_proj
        pooled = torch.cat([
            F.adaptive_avg_pool2d(skip, 1),
            F.adaptive_avg_pool2d(dec_proj, 1),
            F.adaptive_avg_pool2d(diff, 1),
            F.adaptive_avg_pool2d(low, 1),
            F.adaptive_avg_pool2d(high, 1),
        ], dim=1)

        cal_feat = self.channel_calibrator(pooled)
        g_route, g_conf = torch.chunk(self.channel_gate_head(cal_feat), 2, dim=1)

        g_route = torch.sigmoid(g_route)
        g_conf = torch.sigmoid(g_conf)

        a_high = route_spatial * g_route
        a_low = 1.0 - a_high
        conf = conf_spatial * g_conf

        aux = {
            "route_spatial": route_spatial,
            "conf_spatial": conf_spatial,
            "g_route": g_route,
            "g_conf": g_conf,
            "spatial_feat": spatial_feat,
            "cal_feat": cal_feat,
            "a_low": a_low,
            "a_high": a_high,
            "conf": conf,
        }
        return a_low, a_high, conf, aux


class LearnableComponentMixerLiteV2(nn.Module):
    """
    V2 mixer:
    combines local route + global cond_vec bias + spatial cond_map bias.
    """
    def __init__(
        self,
        c_skip: int,
        gate_ch: int,
        mix_ratio: int = 8,
        mix_cap: int = 64,
        use_gn: bool = False,
        use_route_as_bias: bool = True,
    ):
        super().__init__()
        self.use_route_as_bias = use_route_as_bias

        def norm_layer(ch: int):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn
        mix_ch = min(max(c_skip // mix_ratio, 16), mix_cap)

        in_ch = c_skip * 4 + gate_ch

        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, mix_ch, kernel_size=1, bias=bias_flag),
            norm_layer(mix_ch),
            nn.SiLU(inplace=True),
        )

        self.mix_block = nn.Sequential(
            DepthwiseSeparableConv(mix_ch, mix_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(mix_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mix_ch, mix_ch, kernel_size=1, bias=bias_flag),
            norm_layer(mix_ch),
            nn.SiLU(inplace=True),
        )

        self.out_head = nn.Conv2d(mix_ch, c_skip * 2, kernel_size=1, bias=True)

        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def _resize_map(self, x: torch.Tensor, ref: torch.Tensor):
        if x is None:
            return None
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(
        self,
        skip: torch.Tensor,
        dec_proj: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        route_feat: torch.Tensor,
        a_low: torch.Tensor = None,
        a_high: torch.Tensor = None,
        g_low: torch.Tensor = None,
        g_high: torch.Tensor = None,
        m_low_map: torch.Tensor = None,
        m_high_map: torch.Tensor = None,
    ):
        x = torch.cat([skip, dec_proj, low, high, route_feat], dim=1)
        feat = self.mix_block(self.in_proj(x))
        m_low, m_high = torch.chunk(self.out_head(feat), 2, dim=1)

        m_low = torch.tanh(m_low)
        m_high = torch.tanh(m_high)

        if self.use_route_as_bias and (a_low is not None) and (a_high is not None):
            m_low = m_low * (0.5 + 0.5 * a_low)
            m_high = m_high * (0.5 + 0.5 * a_high)

        if g_low is not None:
            m_low = m_low * g_low
        if g_high is not None:
            m_high = m_high * g_high

        m_low_map = self._resize_map(m_low_map, low)
        m_high_map = self._resize_map(m_high_map, high)

        if m_low_map is not None:
            m_low = m_low * m_low_map
        if m_high_map is not None:
            m_high = m_high * m_high_map

        delta = m_low * low + m_high * high

        aux = {
            "mix_feat": feat,
            "m_low": m_low,
            "m_high": m_high,
            "delta_raw": delta,
        }
        return delta, aux


class SeverityAwareCeilingHead(nn.Module):
    """
    Estimate adaptive aggressiveness ceiling from local routing state.

    Outputs:
        sev_alpha_map : spatial boost for effective alpha
        sev_clamp_map : spatial boost for residual clamp range
    """
    def __init__(
        self,
        gate_ch: int,
        hidden: int = 32,
        use_gn: bool = False,
    ):
        super().__init__()

        def norm_layer(ch: int):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn
        in_ch = gate_ch + 7

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=1, bias=bias_flag),
            norm_layer(hidden),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(hidden, hidden, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(hidden),
            nn.SiLU(inplace=True),
        )

        self.alpha_head = nn.Conv2d(hidden, 1, kernel_size=3, padding=1, bias=True)
        self.clamp_head = nn.Conv2d(hidden, 1, kernel_size=3, padding=1, bias=True)

        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)
        nn.init.zeros_(self.clamp_head.weight)
        nn.init.zeros_(self.clamp_head.bias)

    def forward(
        self,
        route_feat: torch.Tensor,
        conf: torch.Tensor,
        a_low: torch.Tensor,
        a_high: torch.Tensor,
        delta_raw: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        aggr_map: torch.Tensor = None,
    ):
        ref = conf.mean(dim=1, keepdim=True)

        if aggr_map is None:
            aggr_map = torch.ones_like(ref)
        elif aggr_map.shape[-2:] != ref.shape[-2:]:
            aggr_map = F.interpolate(
                aggr_map, size=ref.shape[-2:], mode="bilinear", align_corners=False
            )

        delta_e = delta_raw.abs().mean(dim=1, keepdim=True)
        low_e = low.abs().mean(dim=1, keepdim=True)
        high_e = high.abs().mean(dim=1, keepdim=True)

        x = torch.cat([
            route_feat,
            conf.mean(dim=1, keepdim=True),
            a_low.mean(dim=1, keepdim=True),
            a_high.mean(dim=1, keepdim=True),
            aggr_map,
            delta_e,
            low_e,
            high_e,
        ], dim=1)

        feat = self.net(x)

        sev_alpha_map = torch.sigmoid(self.alpha_head(feat))
        sev_clamp_map = torch.sigmoid(self.clamp_head(feat))

        aux = {
            "severity_feat": feat,
            "sev_alpha_map": sev_alpha_map,
            "sev_clamp_map": sev_clamp_map,
        }
        return sev_alpha_map, sev_clamp_map, aux


class ConfidenceBoundedMixerRefinerLiteV3(nn.Module):
    """
    V3 refiner:
    keep V2 local route/conf gating,
    but upgrade aggressiveness from simple modulation
    to adaptive ceiling control.
    """
    def __init__(
        self,
        c_skip: int,
        gate_ch: int,
        alpha_init: float = 0.08,
        max_alpha: float = 0.20,
        max_alpha_ceiling: float = 0.42,
        alpha_boost_scale: float = 0.65,
        clamp_boost_scale: float = 0.90,
        channel_boost_scale: float = 0.35,
        mix_ratio: int = 8,
        mix_cap: int = 64,
        use_gn: bool = False,
        use_soft_clamp: bool = True,
        use_route_as_bias: bool = True,
    ):
        super().__init__()
        self.use_soft_clamp = use_soft_clamp
        self.max_alpha = max_alpha
        self.max_alpha_ceiling = max_alpha_ceiling
        self.alpha_boost_scale = alpha_boost_scale
        self.clamp_boost_scale = clamp_boost_scale
        self.channel_boost_scale = channel_boost_scale

        alpha0 = min(max(alpha_init / max(max_alpha, 1e-6), 1e-4), 1 - 1e-4)
        alpha_raw = torch.log(torch.tensor(alpha0 / (1.0 - alpha0)))
        self.alpha_raw = nn.Parameter(alpha_raw.view(1, 1, 1, 1).repeat(1, c_skip, 1, 1))

        self.mixer = LearnableComponentMixerLiteV2(
            c_skip=c_skip,
            gate_ch=gate_ch,
            mix_ratio=mix_ratio,
            mix_cap=mix_cap,
            use_gn=use_gn,
            use_route_as_bias=use_route_as_bias,
        )

        self.severity_head = SeverityAwareCeilingHead(
            gate_ch=gate_ch,
            hidden=min(max(gate_ch, 24), 48),
            use_gn=use_gn,
        )

    def _soft_clamp_residual(
        self,
        delta: torch.Tensor,
        ref: torch.Tensor,
        conf: torch.Tensor = None,
        aggr_map: torch.Tensor = None,
        clamp_gain: torch.Tensor = None,
    ) -> torch.Tensor:
        limit = ref.abs().mean(dim=1, keepdim=True) + 1e-4

        if conf is not None:
            if conf.shape[-2:] != limit.shape[-2:]:
                conf = F.interpolate(conf, size=limit.shape[-2:], mode="bilinear", align_corners=False)
            conf_limit = 0.75 + 0.65 * conf.mean(dim=1, keepdim=True)
            limit = limit * conf_limit

        if aggr_map is not None:
            if aggr_map.shape[-2:] != limit.shape[-2:]:
                aggr_map = F.interpolate(aggr_map, size=limit.shape[-2:], mode="bilinear", align_corners=False)
            limit = limit * aggr_map

        if clamp_gain is not None:
            if clamp_gain.shape[-2:] != limit.shape[-2:]:
                clamp_gain = F.interpolate(clamp_gain, size=limit.shape[-2:], mode="bilinear", align_corners=False)
            limit = limit * clamp_gain

        return limit * torch.tanh(delta / limit)

    def forward(
        self,
        skip: torch.Tensor,
        dec_proj: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        route_feat: torch.Tensor,
        a_low: torch.Tensor,
        a_high: torch.Tensor,
        conf: torch.Tensor,
        g_low: torch.Tensor = None,
        g_high: torch.Tensor = None,
        g_aggr: torch.Tensor = None,
        m_low_map: torch.Tensor = None,
        m_high_map: torch.Tensor = None,
        aggr_map: torch.Tensor = None,
    ):
        alpha_base = self.max_alpha * torch.sigmoid(self.alpha_raw)

        delta_raw, mix_aux = self.mixer(
            skip=skip,
            dec_proj=dec_proj,
            low=low,
            high=high,
            route_feat=route_feat,
            a_low=a_low,
            a_high=a_high,
            g_low=g_low,
            g_high=g_high,
            m_low_map=m_low_map,
            m_high_map=m_high_map,
        )

        delta = conf * delta_raw

        if g_aggr is not None:
            delta = delta * g_aggr

        if aggr_map is not None:
            if aggr_map.shape[-2:] != delta.shape[-2:]:
                aggr_map = F.interpolate(aggr_map, size=delta.shape[-2:], mode="bilinear", align_corners=False)
            delta = delta * aggr_map

        sev_alpha_map, sev_clamp_map, sev_aux = self.severity_head(
            route_feat=route_feat,
            conf=conf,
            a_low=a_low,
            a_high=a_high,
            delta_raw=delta_raw,
            low=low,
            high=high,
            aggr_map=aggr_map,
        )

        alpha_boost_map = 1.0 + self.alpha_boost_scale * sev_alpha_map
        if alpha_boost_map.shape[-2:] != delta.shape[-2:]:
            alpha_boost_map = F.interpolate(
                alpha_boost_map, size=delta.shape[-2:], mode="bilinear", align_corners=False
            )

        if g_aggr is not None:
            channel_boost = 1.0 + self.channel_boost_scale * torch.relu(g_aggr - 1.0)
        else:
            channel_boost = 1.0

        alpha_eff = alpha_base * channel_boost * alpha_boost_map
        alpha_eff = torch.clamp(alpha_eff, 0.0, self.max_alpha_ceiling)

        clamp_gain = 1.0 + self.clamp_boost_scale * sev_clamp_map

        if self.use_soft_clamp:
            delta = self._soft_clamp_residual(
                delta=delta,
                ref=skip,
                conf=conf,
                aggr_map=aggr_map,
                clamp_gain=clamp_gain,
            )

        skip_hat = skip + alpha_eff * delta

        aux = {
            "delta_raw": delta_raw,
            "delta": delta,
            "m_low": mix_aux["m_low"],
            "m_high": mix_aux["m_high"],
            "mix_feat": mix_aux["mix_feat"],
            "alpha_base": alpha_base,
            "alpha_eff": alpha_eff,
            "alpha_boost_map": alpha_boost_map,
            "channel_boost": channel_boost,
            "clamp_gain": clamp_gain,
            "severity_feat": sev_aux["severity_feat"],
            "sev_alpha_map": sev_aux["sev_alpha_map"],
            "sev_clamp_map": sev_aux["sev_clamp_map"],
        }
        return skip_hat, aux


class DemoProLFSRBlock_V4Lite_V3(nn.Module):
    """
    V3 skip block
    -------------
    Based on V2, but refiner is upgraded to adaptive aggressiveness ceiling
    """
    def __init__(
        self,
        c_skip: int,
        c_dec: int,
        use_gn: bool = False,
        alpha_init: float = 0.08,
        max_alpha: float = 0.20,
        max_alpha_ceiling: float = 0.42,
        alpha_boost_scale: float = 0.65,
        clamp_boost_scale: float = 0.90,
        channel_boost_scale: float = 0.35,
        beta_adapt_init: float = 0.08,
        small_kernel: int = 3,
        small_sigma: float = 0.8,
        large_kernel: int = 5,
        large_sigma: float = 1.2,
        adapt_kernel: int = 3,
        proj_ratio: int = 8,
        bottleneck_cap: int = 64,
        gate_cap: int = 64,
        cal_ratio: int = 16,
        cal_cap: int = 64,
        mix_ratio: int = 8,
        mix_cap: int = 64,
        router_smooth_kernel: int = 3,
        use_soft_clamp: bool = True,
        use_route_as_bias: bool = True,
    ):
        super().__init__()

        proj_ch = min(max(c_skip // proj_ratio, 16), bottleneck_cap)
        gate_ch = min(max(c_skip // proj_ratio, 16), gate_cap)

        def norm_layer(ch: int):
            if use_gn:
                g = min(8, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return nn.GroupNorm(g, ch)
            return nn.Identity()

        bias_flag = not use_gn
        self.use_dec_proj = (c_dec != c_skip)
        self.gate_ch = gate_ch

        if c_dec == c_skip:
            self.dec_proj = nn.Identity()
        else:
            self.dec_proj = nn.Sequential(
                nn.Conv2d(c_dec, c_skip, kernel_size=1, bias=bias_flag),
                norm_layer(c_skip)
            )

        self.skip_reduce = nn.Sequential(
            nn.Conv2d(c_skip, proj_ch, kernel_size=1, bias=bias_flag),
            norm_layer(proj_ch),
            nn.SiLU(inplace=True)
        )
        self.dec_reduce = nn.Sequential(
            nn.Conv2d(c_skip, proj_ch, kernel_size=1, bias=bias_flag),
            norm_layer(proj_ch),
            nn.SiLU(inplace=True)
        )
        self.diff_reduce = nn.Sequential(
            nn.Conv2d(c_skip, proj_ch, kernel_size=1, bias=bias_flag),
            norm_layer(proj_ch),
            nn.SiLU(inplace=True)
        )

        joint_in_ch = proj_ch * 3
        self.context_encoder = nn.Sequential(
            DepthwiseSeparableConv(joint_in_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_ch, gate_ch, kernel_size=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(gate_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )

        self.decomposer = StableLatentDecomposer(
            c_skip=c_skip,
            use_gn=use_gn,
            small_kernel=small_kernel,
            small_sigma=small_sigma,
            large_kernel=large_kernel,
            large_sigma=large_sigma,
            adapt_kernel=adapt_kernel,
            beta_adapt_init=beta_adapt_init,
        )

        self.router = CompressionAwareRouterLite(
            c_skip=c_skip,
            gate_ch=gate_ch,
            cal_ratio=cal_ratio,
            cal_cap=cal_cap,
            use_gn=use_gn,
            smooth_kernel=router_smooth_kernel,
        )

        self.refiner = ConfidenceBoundedMixerRefinerLiteV3(
            c_skip=c_skip,
            gate_ch=gate_ch,
            alpha_init=alpha_init,
            max_alpha=max_alpha,
            max_alpha_ceiling=max_alpha_ceiling,
            alpha_boost_scale=alpha_boost_scale,
            clamp_boost_scale=clamp_boost_scale,
            channel_boost_scale=channel_boost_scale,
            mix_ratio=mix_ratio,
            mix_cap=mix_cap,
            use_gn=use_gn,
            use_soft_clamp=use_soft_clamp,
            use_route_as_bias=use_route_as_bias,
        )

    def forward(
        self,
        skip: torch.Tensor,
        dec: torch.Tensor,
        mid_cond_mod: dict = None,
    ):
        dec_proj = self.dec_proj(dec)

        skip_r = self.skip_reduce(skip)
        dec_r = self.dec_reduce(dec_proj)
        diff_r = self.diff_reduce(skip - dec_proj)

        route_feat = self.context_encoder(torch.cat([skip_r, dec_r, diff_r], dim=1))

        low, high, decomp_aux = self.decomposer(skip)

        a_low, a_high, conf, router_aux = self.router(
            route_feat=route_feat,
            skip=skip,
            dec_proj=dec_proj,
            low=low,
            high=high,
        )

        g_low = None
        g_high = None
        g_aggr = None
        m_low_map = None
        m_high_map = None
        aggr_map = None

        if mid_cond_mod is not None:
            g_low = mid_cond_mod.get("g_low", None)
            g_high = mid_cond_mod.get("g_high", None)
            g_aggr = mid_cond_mod.get("g_aggr", None)
            m_low_map = mid_cond_mod.get("m_low_map", None)
            m_high_map = mid_cond_mod.get("m_high_map", None)
            aggr_map = mid_cond_mod.get("aggr_map", None)

        skip_hat, ref_aux = self.refiner(
            skip=skip,
            dec_proj=dec_proj,
            low=low,
            high=high,
            route_feat=route_feat,
            a_low=a_low,
            a_high=a_high,
            conf=conf,
            g_low=g_low,
            g_high=g_high,
            g_aggr=g_aggr,
            m_low_map=m_low_map,
            m_high_map=m_high_map,
            aggr_map=aggr_map,
        )

        aux = {
            "route_feat": route_feat,
            "low_base": decomp_aux["low_base"],
            "low": decomp_aux["low"],
            "high": decomp_aux["high"],
            "route_spatial": router_aux["route_spatial"],
            "conf_spatial": router_aux["conf_spatial"],
            "g_route": router_aux["g_route"],
            "g_conf": router_aux["g_conf"],
            "a_low": router_aux["a_low"],
            "a_high": router_aux["a_high"],
            "conf": router_aux["conf"],
            "spatial_feat": router_aux["spatial_feat"],
            "cal_feat": router_aux["cal_feat"],
            "m_low": ref_aux["m_low"],
            "m_high": ref_aux["m_high"],
            "delta_raw": ref_aux["delta_raw"],
            "delta": ref_aux["delta"],
            "mix_feat": ref_aux["mix_feat"],
            "alpha_base": ref_aux["alpha_base"],
            "alpha_eff": ref_aux["alpha_eff"],
            "alpha_boost_map": ref_aux["alpha_boost_map"],
            "channel_boost": ref_aux["channel_boost"],
            "clamp_gain": ref_aux["clamp_gain"],
            "severity_feat": ref_aux["severity_feat"],
            "sev_alpha_map": ref_aux["sev_alpha_map"],
            "sev_clamp_map": ref_aux["sev_clamp_map"],
            "mid_g_low": g_low,
            "mid_g_high": g_high,
            "mid_g_aggr": g_aggr,
            "mid_m_low_map": m_low_map,
            "mid_m_high_map": m_high_map,
            "mid_aggr_map": aggr_map,
            "use_dec_proj": self.use_dec_proj,
        }
        return skip_hat, aux