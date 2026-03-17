import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedDepthwisePrototype(nn.Module):
    """
    Fixed latent frequency prototype implemented by depthwise local aggregation.
    This is used as a stable prior in latent feature space.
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
        return F.conv2d(
            x,
            self.weight,
            stride=1,
            padding=self.padding,
            groups=self.channels
        )


class FixedMapSmoother(nn.Module):
    """
    Lightweight smoother for routing / confidence maps.
    """
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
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
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        bias: bool = True,
    ):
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
    Tiny learnable residual prototype in latent space.
    Zero initialization keeps the block close to stable fixed prototypes at warmup.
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


class LatentPrototypeBank(nn.Module):
    """
    Module 1: Latent Prototype Bank

    Decomposes latent skip features into:
    - stable low-frequency latent component
    - residual/detail latent component

    It uses:
    - one fine-scale fixed prototype
    - one coarse-scale fixed prototype
    - one tiny learnable residual prototype
    """
    def __init__(
        self,
        c_skip: int,
        gate_ch: int,
        use_gn: bool = False,
        small_kernel: int = 3,
        small_sigma: float = 0.8,
        large_kernel: int = 5,
        large_sigma: float = 1.2,
        adapt_kernel: int = 3,
        beta_adapt_init: float = 0.08,
    ):
        super().__init__()

        self.proto_fine = FixedDepthwisePrototype(
            channels=c_skip,
            kernel_size=small_kernel,
            sigma=small_sigma,
        )
        self.proto_coarse = FixedDepthwisePrototype(
            channels=c_skip,
            kernel_size=large_kernel,
            sigma=large_sigma,
        )
        self.proto_residual = LearnableResidualPrototype(
            channels=c_skip,
            kernel_size=adapt_kernel,
            use_gn=use_gn,
        )

        self.prototype_mixer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_ch, max(gate_ch // 2, 8), kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(gate_ch // 2, 8), 3, kernel_size=1, bias=True),
        )

        self.beta_adapt = nn.Parameter(torch.full((1, 1, 1, 1), beta_adapt_init))

    def forward(self, skip: torch.Tensor, route_feat: torch.Tensor):
        low_fine = self.proto_fine(skip)
        low_coarse = self.proto_coarse(skip)

        low_mid = 0.5 * (low_fine + low_coarse)
        low_residual = low_mid + self.beta_adapt.clamp(0.0, 0.20) * torch.tanh(
            self.proto_residual(skip)
        )

        mix_logits = self.prototype_mixer(route_feat)
        mix_w = torch.softmax(mix_logits, dim=1)

        w_fine = mix_w[:, 0:1]
        w_coarse = mix_w[:, 1:2]
        w_residual = mix_w[:, 2:3]

        low = w_fine * low_fine + w_coarse * low_coarse + w_residual * low_residual
        high = skip - low

        aux = {
            "low_fine": low_fine,
            "low_coarse": low_coarse,
            "low_residual": low_residual,
            "freq_w_fine": w_fine,
            "freq_w_coarse": w_coarse,
            "freq_w_residual": w_residual,
            "low": low,
            "high": high,
        }
        return low, high, aux


class FrequencySelectiveRouter(nn.Module):
    """
    Module 2: Frequency-Selective Router

    Learns a prototype-aware assignment map that determines whether
    a latent position should favor:
    - low-frequency suppression
    - detail-preserving propagation
    """
    def __init__(
        self,
        gate_ch: int,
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

        # prototype-aware routing:
        # route_feat + pooled low/high prototype summaries
        self.trunk = nn.Sequential(
            DepthwiseSeparableConv(gate_ch + 2, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(gate_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )

        self.assign_head = nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        self.smoother = FixedMapSmoother(1, kernel_size=smooth_kernel)

    def _safe_map(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(x)
        x = self.smoother(x)
        return torch.clamp(x, 0.0, 1.0)

    def forward(self, route_feat: torch.Tensor, low: torch.Tensor, high: torch.Tensor):
        low_summary = low.abs().mean(dim=1, keepdim=True)
        high_summary = high.abs().mean(dim=1, keepdim=True)

        x = torch.cat([route_feat, low_summary, high_summary], dim=1)
        feat = self.trunk(x)

        assign = self._safe_map(self.assign_head(feat))
        a_high = assign
        a_low = 1.0 - assign

        aux = {
            "assign": assign,
            "router_feat": feat,
        }
        return a_low, a_high, aux


class ConfidenceBoundedPropagation(nn.Module):
    """
    Module 3: Confidence-Bounded Propagation

    Estimates how much routed latent correction should be propagated,
    and performs conservative bounded residual transmission.
    """
    def __init__(
        self,
        c_skip: int,
        gate_ch: int,
        use_gn: bool = False,
        alpha_init: float = 0.08,
        beta_high_init: float = 0.025,
        smooth_kernel: int = 3,
        use_soft_clamp: bool = True,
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

        self.use_soft_clamp = use_soft_clamp

        self.conf_trunk = nn.Sequential(
            DepthwiseSeparableConv(gate_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )
        self.conf_head = nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        self.smoother = FixedMapSmoother(1, kernel_size=smooth_kernel)

        self.lambda_low_raw = nn.Parameter(torch.zeros(1, c_skip, 1, 1))
        self.lambda_high_raw = nn.Parameter(torch.full((1, c_skip, 1, 1), -2.2))

        self.alpha = nn.Parameter(torch.full((1, c_skip, 1, 1), alpha_init))
        self.beta_high = nn.Parameter(torch.full((1, c_skip, 1, 1), beta_high_init))

    def _safe_map(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(x)
        x = self.smoother(x)
        return torch.clamp(x, 0.0, 1.0)

    def _soft_clamp_residual(self, delta: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        limit = ref.abs().mean(dim=1, keepdim=True) + 1e-4
        return limit * torch.tanh(delta / limit)

    def forward(
        self,
        skip: torch.Tensor,
        route_feat: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        a_low: torch.Tensor,
        a_high: torch.Tensor,
    ):
        conf_feat = self.conf_trunk(route_feat)
        conf = self._safe_map(self.conf_head(conf_feat))

        lambda_low = torch.sigmoid(self.lambda_low_raw)
        lambda_high = torch.sigmoid(self.lambda_high_raw)
        beta_high = torch.clamp(self.beta_high, min=0.0, max=0.20)

        delta_low = - lambda_low * a_low * low
        delta_high = beta_high * lambda_high * a_high * high
        delta = conf * (delta_low + delta_high)

        if self.use_soft_clamp:
            delta = self._soft_clamp_residual(delta, skip)

        alpha = torch.clamp(self.alpha, min=0.0, max=0.25)
        skip_hat = skip + alpha * delta

        aux = {
            "conf": conf,
            "conf_feat": conf_feat,
            "delta_low": delta_low,
            "delta_high": delta_high,
            "delta": delta,
        }
        return skip_hat, aux


class DemoProLFSRBlock(nn.Module):
    """
    DemoProLFSRBlock
    ----------------
    Latent Frequency-Selective Routing Block for diffusion U-Net skip propagation.

    It consists of three sub-modules:
    1) Latent Prototype Bank
    2) Frequency-Selective Router
    3) Confidence-Bounded Propagation

    Design principles:
    - acts on latent skip features, not pixel-space images
    - preserves stable latent priors with lightweight adaptive flexibility
    - performs selective and conservative skip propagation
    """

    def __init__(
        self,
        c_skip: int,
        c_dec: int,
        use_gn: bool = False,
        alpha_init: float = 0.08,
        beta_high_init: float = 0.025,
        beta_adapt_init: float = 0.08,
        small_kernel: int = 3,
        small_sigma: float = 0.8,
        large_kernel: int = 5,
        large_sigma: float = 1.2,
        adapt_kernel: int = 3,
        proj_ratio: int = 8,
        bottleneck_cap: int = 64,
        gate_cap: int = 64,
        router_smooth_kernel: int = 3,
        conf_smooth_kernel: int = 3,
        use_soft_clamp: bool = True,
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

        # -------------------------------------------------
        # latent state discrepancy encoding
        # -------------------------------------------------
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

        # three core sub-modules
        self.prototype_bank = LatentPrototypeBank(
            c_skip=c_skip,
            gate_ch=gate_ch,
            use_gn=use_gn,
            small_kernel=small_kernel,
            small_sigma=small_sigma,
            large_kernel=large_kernel,
            large_sigma=large_sigma,
            adapt_kernel=adapt_kernel,
            beta_adapt_init=beta_adapt_init,
        )

        self.router = FrequencySelectiveRouter(
            gate_ch=gate_ch,
            use_gn=use_gn,
            smooth_kernel=router_smooth_kernel,
        )

        self.propagation = ConfidenceBoundedPropagation(
            c_skip=c_skip,
            gate_ch=gate_ch,
            use_gn=use_gn,
            alpha_init=alpha_init,
            beta_high_init=beta_high_init,
            smooth_kernel=conf_smooth_kernel,
            use_soft_clamp=use_soft_clamp,
        )

    def forward(self, skip: torch.Tensor, dec: torch.Tensor):
        # latent state discrepancy encoding
        dec_proj = self.dec_proj(dec)

        skip_r = self.skip_reduce(skip)
        dec_r = self.dec_reduce(dec_proj)
        diff_r = self.diff_reduce(skip - dec_proj)

        route_feat = self.context_encoder(torch.cat([skip_r, dec_r, diff_r], dim=1))

        # Module 1: Latent Prototype Bank
        low, high, proto_aux = self.prototype_bank(skip, route_feat)

        # Module 2: Frequency-Selective Router
        a_low, a_high, router_aux = self.router(route_feat, low, high)

        # Module 3: Confidence-Bounded Propagation
        skip_hat, prop_aux = self.propagation(
            skip=skip,
            route_feat=route_feat,
            low=low,
            high=high,
            a_low=a_low,
            a_high=a_high,
        )

        aux = {
            "route_feat": route_feat,
            "a_low": a_low,
            "a_high": a_high,
            "conf": prop_aux["conf"],
            "low": proto_aux["low"],
            "high": proto_aux["high"],
            "low_fine": proto_aux["low_fine"],
            "low_coarse": proto_aux["low_coarse"],
            "low_residual": proto_aux["low_residual"],
            "freq_w_fine": proto_aux["freq_w_fine"],
            "freq_w_coarse": proto_aux["freq_w_coarse"],
            "freq_w_residual": proto_aux["freq_w_residual"],
            "delta_low": prop_aux["delta_low"],
            "delta_high": prop_aux["delta_high"],
            "delta": prop_aux["delta"],
            "router_feat": router_aux["router_feat"],
            "conf_feat": prop_aux["conf_feat"],
            "use_dec_proj": self.use_dec_proj,
        }
        return skip_hat, aux