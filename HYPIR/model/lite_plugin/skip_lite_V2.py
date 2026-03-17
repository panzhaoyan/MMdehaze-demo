import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedGaussianBlur(nn.Module):
    """
    Fixed depthwise Gaussian blur.
    Used as a stable low-pass operator to avoid learned weird filters
    that may worsen pseudo-blocking artifacts.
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


class FixedAvgBlur(nn.Module):
    """
    Fixed lightweight local smoother for route / mask maps.
    This is important to reduce spatially fragmented gating,
    which often leads to patchy / blocking-like artifacts.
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
        bias: bool = True
    ):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=kernel_size,
            padding=padding, groups=in_ch, bias=bias
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class DemoPro5LiteV1Tiny(nn.Module):
    """
    DemoPro5LiteV1Tiny

    Design target:
    - tiny / lite skip purification unit
    - prioritize stability and practical workability
    - reduce pseudo-blocking risk
    - suitable for diffusion U-Net skip connections

    Main changes vs more aggressive versions:
    1) fixed low-pass kernels
    2) single route map + complementary routing
    3) smoothed masks / routes
    4) residual correction only
    5) very weak high-frequency compensation by default
    """

    def __init__(
        self,
        c_skip: int,
        c_dec: int,
        use_gn: bool = False,
        alpha_init: float = 0.08,          # overall residual strength
        beta_high_init: float = 0.03,      # weak high-frequency compensation
        lowpass_kernel_small: int = 3,
        lowpass_sigma_small: float = 0.8,
        lowpass_kernel_large: int = 5,
        lowpass_sigma_large: float = 1.2,
        proj_ratio: int = 8,
        bottleneck_cap: int = 64,
        gate_cap: int = 64,
        mask_smooth_kernel: int = 3,
        route_smooth_kernel: int = 3,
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
        self.use_soft_clamp = use_soft_clamp

        # -------------------------------------------------
        # 1) decoder projection
        # -------------------------------------------------
        self.dec_proj = nn.Sequential(
            nn.Conv2d(c_dec, c_skip, kernel_size=1, bias=bias_flag),
            norm_layer(c_skip)
        )

        # -------------------------------------------------
        # 2) compact tri-branch encoding
        # -------------------------------------------------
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
        self.joint_fuse = nn.Sequential(
            DepthwiseSeparableConv(joint_in_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_ch, gate_ch, kernel_size=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )

        self.shared_gate = nn.Sequential(
            DepthwiseSeparableConv(gate_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )

        # -------------------------------------------------
        # 3) single route map (complementary routing)
        # -------------------------------------------------
        self.route_head = nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        self.route_smooth = FixedAvgBlur(1, kernel_size=route_smooth_kernel)

        # -------------------------------------------------
        # 4) fixed dual-scale low-pass bank
        # -------------------------------------------------
        self.lowpass_small = FixedGaussianBlur(
            channels=c_skip,
            kernel_size=lowpass_kernel_small,
            sigma=lowpass_sigma_small,
        )
        self.lowpass_large = FixedGaussianBlur(
            channels=c_skip,
            kernel_size=lowpass_kernel_large,
            sigma=lowpass_sigma_large,
        )

        # global frequency mixing is kept simple and stable
        self.freq_selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_ch, max(gate_ch // 2, 8), kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(gate_ch // 2, 8), 2, kernel_size=1, bias=True)
        )

        # -------------------------------------------------
        # 5) smooth low/high mask heads
        # -------------------------------------------------
        self.low_head = nn.Sequential(
            DepthwiseSeparableConv(gate_ch + 1, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        )

        self.high_head = nn.Sequential(
            DepthwiseSeparableConv(gate_ch + 1, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_ch, 1, kernel_size=3, padding=1, bias=True)
        )

        self.mask_smooth = FixedAvgBlur(1, kernel_size=mask_smooth_kernel)

        # -------------------------------------------------
        # 6) bounded strengths
        # low suppression can be moderate
        # high compensation should be weak by default
        # -------------------------------------------------
        self.lambda_low_raw = nn.Parameter(torch.zeros(1, c_skip, 1, 1))
        self.lambda_high_raw = nn.Parameter(torch.full((1, c_skip, 1, 1), -2.0))

        # overall residual safeguard
        self.alpha = nn.Parameter(torch.full((1, c_skip, 1, 1), alpha_init))

        # extra scalar for weak high-frequency branch
        self.beta_high = nn.Parameter(torch.full((1, c_skip, 1, 1), beta_high_init))

    def _safe_sigmoid_map(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(x)
        x = self.mask_smooth(x)
        return torch.clamp(x, 0.0, 1.0)

    def _soft_clamp_residual(self, delta: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Soft amplitude limiter to prevent overly strong correction,
        which is often related to pseudo-blocking or local over-sharpening.
        """
        limit = ref.abs().mean(dim=1, keepdim=True) + 1e-4
        return limit * torch.tanh(delta / limit)

    def forward(self, skip: torch.Tensor, dec: torch.Tensor):
        # -------------------------------------------------
        # 1) decoder projection
        # -------------------------------------------------
        dec_proj = self.dec_proj(dec)

        # -------------------------------------------------
        # 2) compact joint encoding
        # -------------------------------------------------
        skip_r = self.skip_reduce(skip)
        dec_r = self.dec_reduce(dec_proj)
        diff_r = self.diff_reduce(skip - dec_proj)

        joint = self.joint_fuse(torch.cat([skip_r, dec_r, diff_r], dim=1))
        gate_feat = self.shared_gate(joint)

        # -------------------------------------------------
        # 3) complementary routing
        # one route only -> smoother and more stable than dual independent routes
        # -------------------------------------------------
        route_logits = self.route_head(gate_feat)
        r_high = torch.sigmoid(route_logits)
        r_high = self.route_smooth(r_high)
        r_high = torch.clamp(r_high, 0.0, 1.0)
        r_low = 1.0 - r_high

        # -------------------------------------------------
        # 4) stable dual-scale low-pass mixing
        # -------------------------------------------------
        low_small = self.lowpass_small(skip)
        low_large = self.lowpass_large(skip)

        freq_logits = self.freq_selector(gate_feat)   # [B, 2, 1, 1]
        freq_w = torch.softmax(freq_logits, dim=1)
        w_small = freq_w[:, 0:1]
        w_large = freq_w[:, 1:2]

        low = w_small * low_small + w_large * low_large
        high = skip - low

        # -------------------------------------------------
        # 5) smooth low/high masks
        # -------------------------------------------------
        low_in = torch.cat([gate_feat, r_low], dim=1)
        high_in = torch.cat([gate_feat, r_high], dim=1)

        m_low = self._safe_sigmoid_map(self.low_head(low_in))
        m_high = self._safe_sigmoid_map(self.high_head(high_in))

        # -------------------------------------------------
        # 6) bounded strengths
        # -------------------------------------------------
        lambda_low = torch.sigmoid(self.lambda_low_raw)      # [0, 1]
        lambda_high = torch.sigmoid(self.lambda_high_raw)    # starts very small
        beta_high = torch.clamp(self.beta_high, min=0.0, max=0.25)

        # -------------------------------------------------
        # 7) residual correction only
        #
        # low branch: suppress unstable / haze-heavy low-frequency content
        # high branch: only very weak compensation, not aggressive enhancement
        # -------------------------------------------------
        delta_low = - lambda_low * m_low * r_low * low
        delta_high = beta_high * lambda_high * m_high * r_high * high

        delta = delta_low + delta_high

        if self.use_soft_clamp:
            delta = self._soft_clamp_residual(delta, skip)

        alpha = torch.clamp(self.alpha, min=0.0, max=0.25)
        skip_hat = skip + alpha * delta

        aux = {
            "r_low": r_low,
            "r_high": r_high,
            "m_low": m_low,
            "m_high": m_high,
            "freq_w_small": w_small,
            "freq_w_large": w_large,
            "low": low,
            "high": high,
            "delta_low": delta_low,
            "delta_high": delta_high,
            "delta": delta,
            "gate_feat": gate_feat,
        }
        return skip_hat, aux