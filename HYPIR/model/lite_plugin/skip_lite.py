import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianLowPassLite(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, sigma: float = 1.0):
        super().__init__()
        assert kernel_size % 2 == 1
        self.padding = kernel_size // 2

        ax = torch.arange(kernel_size).float() - kernel_size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()

        weight = kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
        self.weight = nn.Parameter(weight)
        self.groups = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight / (self.weight.sum(dim=(2, 3), keepdim=True) + 1e-6)
        return F.conv2d(x, w, stride=1, padding=self.padding, groups=self.groups)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1, bias: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, padding=padding, groups=in_ch, bias=bias)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.pw(self.dw(x))


class DemoPro4LiteV2Tiny(nn.Module):
    """
    A parameter-compressed tiny version of DemoPro4Lite-V2.
    Role: skip purification / routing unit for diffusion U-Net skip connections.
    """
    def __init__(
        self,
        c_skip: int,
        c_dec: int,
        use_gn: bool = False,
        alpha_init: float = 0.1,
        lowpass_kernel_small: int = 3,
        lowpass_sigma_small: float = 0.8,
        lowpass_kernel_large: int = 5,
        lowpass_sigma_large: float = 1.2,
        proj_ratio: int = 8,          # stronger compression
        bottleneck_cap: int = 64,     # hard cap for tiny design
        gate_cap: int = 64,
        per_channel_alpha: bool = True,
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

        # -----------------------------------------
        # 1) lightweight decoder projection
        # -----------------------------------------
        self.dec_proj = nn.Sequential(
            nn.Conv2d(c_dec, c_skip, kernel_size=1, bias=bias_flag),
            norm_layer(c_skip)
        )

        # -----------------------------------------
        # 2) tri-branch compact projection
        #    instead of directly processing 3*c_skip
        # -----------------------------------------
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

        # compact joint fusion
        joint_in_ch = proj_ch * 3
        self.joint_fuse = nn.Sequential(
            DepthwiseSeparableConv(joint_in_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_ch, gate_ch, kernel_size=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )

        # -----------------------------------------
        # 3) shared gate feature extractor
        # -----------------------------------------
        self.shared_gate = nn.Sequential(
            DepthwiseSeparableConv(gate_ch, gate_ch, kernel_size=3, padding=1, bias=bias_flag),
            norm_layer(gate_ch),
            nn.SiLU(inplace=True),
        )

        # -----------------------------------------
        # 4) dual route head
        # -----------------------------------------
        self.route_head = nn.Conv2d(gate_ch, 2, kernel_size=3, padding=1, bias=True)

        # -----------------------------------------
        # 5) adaptive dual-scale low-pass bank
        # -----------------------------------------
        self.lowpass_small = GaussianLowPassLite(
            channels=c_skip,
            kernel_size=lowpass_kernel_small,
            sigma=lowpass_sigma_small,
        )
        self.lowpass_large = GaussianLowPassLite(
            channels=c_skip,
            kernel_size=lowpass_kernel_large,
            sigma=lowpass_sigma_large,
        )

        self.freq_selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_ch, max(gate_ch // 2, 8), kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(gate_ch // 2, 8), 2, kernel_size=1, bias=True)
        )

        # -----------------------------------------
        # 6) tiny low/high heads
        # -----------------------------------------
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

        # bounded strengths
        self.lambda_low_raw = nn.Parameter(torch.zeros(1, c_skip, 1, 1))
        self.lambda_high_raw = nn.Parameter(torch.zeros(1, c_skip, 1, 1))

        # residual safeguard
        if per_channel_alpha:
            self.alpha = nn.Parameter(torch.full((1, c_skip, 1, 1), alpha_init))
        else:
            self.alpha = nn.Parameter(torch.full((1, 1, 1, 1), alpha_init))

    def forward(self, skip: torch.Tensor, dec: torch.Tensor):
        # 1) decoder projection
        dec_proj = self.dec_proj(dec)

        # 2) compact tri-branch joint encoding
        skip_r = self.skip_reduce(skip)
        dec_r = self.dec_reduce(dec_proj)
        diff_r = self.diff_reduce(skip - dec_proj)

        joint_in = torch.cat([skip_r, dec_r, diff_r], dim=1)
        joint = self.joint_fuse(joint_in)      # [B, gate_ch, H, W]
        gate_feat = self.shared_gate(joint)    # [B, gate_ch, H, W]

        # 3) dual route maps
        route = self.route_head(gate_feat)
        r_low, r_high = torch.chunk(route, 2, dim=1)
        r_low = torch.sigmoid(r_low)
        r_high = torch.sigmoid(r_high)

        # 4) adaptive dual-scale low-pass mixing
        low_small = self.lowpass_small(skip)
        low_large = self.lowpass_large(skip)

        freq_logits = self.freq_selector(gate_feat)   # [B,2,1,1]
        freq_w = torch.softmax(freq_logits, dim=1)
        w_small = freq_w[:, 0:1]
        w_large = freq_w[:, 1:2]

        low = w_small * low_small + w_large * low_large
        high = skip - low

        # 5) bounded strengths
        lambda_low = torch.sigmoid(self.lambda_low_raw)
        lambda_high = torch.sigmoid(self.lambda_high_raw)

        # 6) low suppression / high enhancement
        low_in = torch.cat([gate_feat, r_low], dim=1)
        high_in = torch.cat([gate_feat, r_high], dim=1)

        m_low = torch.sigmoid(self.low_head(low_in))
        m_high = torch.sigmoid(self.high_head(high_in))

        low_term = low * (1.0 - lambda_low * m_low * (1.0 + r_low))
        high_term = high * (1.0 + lambda_high * m_high * r_high)

        # 7) residual-safe output
        raw_hat = low_term + high_term
        skip_hat = skip + self.alpha * (raw_hat - skip)

        aux = {
            "r_low": r_low,
            "r_high": r_high,
            "m_low": m_low,
            "m_high": m_high,
            "freq_w_small": w_small,
            "freq_w_large": w_large,
            "low": low,
            "high": high,
            "raw_hat": raw_hat,
            "gate_feat": gate_feat,
        }
        return skip_hat, aux