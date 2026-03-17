import types
from typing import List, Optional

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
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p),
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


class FixedAvgBlur(nn.Module):
    """
    Stable low-pass prior branch for atmospheric / smooth cues.
    """
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        assert kernel_size % 2 == 1
        self.padding = kernel_size // 2
        kernel = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size * kernel_size)
        weight = kernel.repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, stride=1, padding=self.padding, groups=self.channels)


class SobelEdgeExtractor(nn.Module):
    """
    Stable edge prior branch for detail/structure cues.
    """
    def __init__(self, channels: int):
        super().__init__()
        gx = torch.tensor(
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        gy = torch.tensor(
            [[-1, -2, -1],
             [ 0,  0,  0],
             [ 1,  2,  1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("gx", gx.repeat(channels, 1, 1, 1))
        self.register_buffer("gy", gy.repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ex = F.conv2d(x, self.gx, padding=1, groups=self.channels)
        ey = F.conv2d(x, self.gy, padding=1, groups=self.channels)
        e = torch.sqrt(ex * ex + ey * ey + 1e-6)
        return e


# =========================================================
# Middle plugin
# =========================================================

class MiddleCondPluginV5(nn.Module):
    """
    Middle plugin:
    - extracts coarse degradation-aware condition
    - does NOT perform aggressive residual restoration
    - provides cond vector + cond map for skip routers

    Input : mid hidden state [B, C, H, W]
    Output: refined hidden state + stores condition buffers
    """
    def __init__(self, channels: int = 1280, cond_dim: int = 128):
        super().__init__()
        self.channels = channels
        self.cond_dim = cond_dim

        bottleneck = min(256, channels // 4)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, bottleneck, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(bottleneck, kernel_size=3, expansion=1.5),
            nn.SiLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_mlp = nn.Sequential(
            nn.Conv2d(bottleneck, bottleneck, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(bottleneck, cond_dim, kernel_size=1, bias=True),
        )

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(bottleneck, cond_dim, kernel_size=1, bias=True),
        )

        # very light residual calibration, intentionally weak
        self.res_scale = nn.Parameter(torch.tensor(0.05))
        self.out_proj = nn.Conv2d(bottleneck, channels, kernel_size=1, bias=True)

        self.last_cond_vec = None
        self.last_cond_map = None

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        feat = self.pre(x)

        cond_vec = self.global_mlp(self.global_pool(feat))   # [B, cond_dim, 1, 1]
        cond_map = self.spatial_proj(feat)                   # [B, cond_dim, H, W]

        self.last_cond_vec = cond_vec
        self.last_cond_map = cond_map

        delta = self.out_proj(feat)
        out = x + self.res_scale * delta
        return out


# =========================================================
# Skip plugin
# =========================================================

class AtmosphericBranch(nn.Module):
    """
    Branch for haze / smooth / low-frequency atmospheric cues.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.blur = FixedAvgBlur(channels, kernel_size=5)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(channels, kernel_size=5, expansion=1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blur(x)
        x = self.proj(x)
        return x


class DetailBranch(nn.Module):
    """
    Branch for edges / structure / local detail repair.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.edge = SobelEdgeExtractor(channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(channels, kernel_size=3, expansion=1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge = self.edge(x)
        x = self.fuse(torch.cat([x, edge], dim=1))
        return x


class TinyDetailRefiner(nn.Module):
    """
    Final lightweight refinement for late decoder stages.
    Use only on the last selected skip stage if needed.
    """
    def __init__(self, channels: int):
        super().__init__()
        hidden = min(128, channels)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=max(1, hidden // 8), bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.net(x)


class DegradationAwareSkipRouterV5(nn.Module):
    """
    Core skip router:
    - takes skip feature + decoder feature + optional middle cond
    - builds two routes:
        1) atmospheric/smooth branch
        2) detail/repair branch
    - predicts spatially adaptive routing maps

    Output channel == skip channel
    """
    def __init__(
        self,
        skip_channels: int,
        dec_channels: int,
        cond_dim: int = 128,
        use_final_refiner: bool = False,
    ):
        super().__init__()
        self.skip_channels = skip_channels
        self.dec_channels = dec_channels
        self.cond_dim = cond_dim
        self.use_final_refiner = use_final_refiner

        self.skip_norm = LayerNorm2d(skip_channels)
        self.dec_proj = nn.Conv2d(dec_channels, skip_channels, kernel_size=1, bias=True)

        self.atm_branch = AtmosphericBranch(skip_channels)
        self.det_branch = DetailBranch(skip_channels)

        mix_in = skip_channels * 2 + cond_dim
        hidden = min(256, max(64, skip_channels // 2))

        self.router = nn.Sequential(
            nn.Conv2d(mix_in, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(hidden, kernel_size=3, expansion=1.5),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 2 * skip_channels, kernel_size=1, bias=True),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(skip_channels * 2, skip_channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(skip_channels, kernel_size=3, expansion=1.0),
        )

        self.final_refiner = TinyDetailRefiner(skip_channels) if use_final_refiner else nn.Identity()

    def forward(
        self,
        skip: torch.Tensor,
        dec: torch.Tensor,
        cond_vec: Optional[torch.Tensor] = None,
        cond_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = skip.shape

        skip_n = self.skip_norm(skip)
        dec_p = self.dec_proj(dec)
        if dec_p.shape[-2:] != (h, w):
            dec_p = F.interpolate(dec_p, size=(h, w), mode="bilinear", align_corners=False)

        s_atm = self.atm_branch(skip_n)
        s_det = self.det_branch(skip_n)

        if cond_map is not None:
            cond = cond_map
            if cond.shape[-2:] != (h, w):
                cond = F.interpolate(cond, size=(h, w), mode="bilinear", align_corners=False)
        elif cond_vec is not None:
            cond = cond_vec.expand(-1, -1, h, w)
        else:
            cond = skip.new_zeros((b, self.cond_dim, h, w))

        joint = torch.cat([skip_n, dec_p, cond], dim=1)
        gates = self.router(joint)
        g_atm, g_det = gates.chunk(2, dim=1)
        g_atm = torch.sigmoid(g_atm)
        g_det = torch.sigmoid(g_det)

        routed = g_atm * s_atm + g_det * s_det
        out = self.out_proj(torch.cat([routed, dec_p], dim=1))
        out = skip + out
        out = self.final_refiner(out)
        return out


# =========================================================
# Hook helpers
# =========================================================

def _get_res_hidden_states_tuple(res_hidden_states_tuple):
    if isinstance(res_hidden_states_tuple, tuple):
        return list(res_hidden_states_tuple)
    elif isinstance(res_hidden_states_tuple, list):
        return res_hidden_states_tuple
    else:
        raise TypeError(f"Unsupported res_hidden_states_tuple type: {type(res_hidden_states_tuple)}")


def _find_upblock_skip_channels(up_block) -> List[int]:
    """
    Infer skip channels from resnets inside an up block.
    For diffusers UNet2DConditionModel up block:
    each resnet often has in_channels = prev + skip_channels
    and out_channels = decoder channels of this block.
    Hence skip_channels ~= in_channels - out_channels
    """
    skip_channels = []
    if not hasattr(up_block, "resnets"):
        return skip_channels

    for resnet in up_block.resnets:
        in_ch = getattr(resnet, "in_channels", None)
        out_ch = getattr(resnet, "out_channels", None)
        if in_ch is None or out_ch is None:
            skip_channels.append(out_ch if out_ch is not None else 320)
        else:
            sc = max(1, in_ch - out_ch)
            skip_channels.append(sc)
    return skip_channels


# =========================================================
# Attach middle plugin
# =========================================================

def attach_middle_plugin_v5(unet, channels: int = 1280, cond_dim: int = 128):
    """
    Attach a lightweight middle condition plugin to unet.mid_block.
    Stores:
        unet.middle_plugin_v5.last_cond_vec
        unet.middle_plugin_v5.last_cond_map
    """
    middle_plugin = MiddleCondPluginV5(channels=channels, cond_dim=cond_dim)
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
# Attach skip routers
# =========================================================

def attach_skip_router_v5(
    unet,
    block_ids: List[int] = [1, 2],
    cond_dim: int = 128,
    use_final_refiner_on_last: bool = True,
):
    """
    Attach degradation-aware skip routers to selected up_blocks.

    Strategy:
    - selected up_blocks are patched
    - each resnet consumption of skip will be preprocessed by a router
    - router uses:
        skip feature
        current decoder hidden_states
        middle cond (if available)
    """
    if not hasattr(unet, "up_blocks"):
        raise AttributeError("UNet has no up_blocks")

    router_container = nn.ModuleDict()

    for bid in block_ids:
        up_block = unet.up_blocks[bid]
        if not hasattr(up_block, "resnets"):
            continue

        dec_channels = getattr(up_block.resnets[0], "out_channels", None)
        if dec_channels is None:
            dec_channels = getattr(up_block, "out_channels", None)
        if dec_channels is None:
            dec_channels = 320

        inferred_skip_channels = _find_upblock_skip_channels(up_block)
        if len(inferred_skip_channels) == 0:
            inferred_skip_channels = [dec_channels] * len(up_block.resnets)

        block_routers = nn.ModuleList()
        for i, sc in enumerate(inferred_skip_channels):
            use_final = use_final_refiner_on_last and (bid == block_ids[-1]) and (i == len(inferred_skip_channels) - 1)
            block_routers.append(
                DegradationAwareSkipRouterV5(
                    skip_channels=sc,
                    dec_channels=dec_channels,
                    cond_dim=cond_dim,
                    use_final_refiner=use_final,
                )
            )

        router_container[f"up_{bid}"] = block_routers

    unet.skip_router_v5 = router_container

    for bid in block_ids:
        up_block = unet.up_blocks[bid]
        original_forward = up_block.forward

        def make_new_forward(block_id, old_forward):
            def new_forward(self, hidden_states, res_hidden_states_tuple, *args, **kwargs):
                res_list = _get_res_hidden_states_tuple(res_hidden_states_tuple)
                routers = self._parent_unet.skip_router_v5[f"up_{block_id}"]

                cond_vec = None
                cond_map = None
                if hasattr(self._parent_unet, "middle_plugin_v5"):
                    cond_vec = self._parent_unet.middle_plugin_v5.last_cond_vec
                    cond_map = self._parent_unet.middle_plugin_v5.last_cond_map

                # diffusers upblock consumes skip tensors in reverse order
                num_use = min(len(routers), len(res_list))
                for i in range(1, num_use + 1):
                    skip = res_list[-i]
                    skip = routers[-i](skip=skip, dec=hidden_states, cond_vec=cond_vec, cond_map=cond_map)
                    res_list[-i] = skip

                return old_forward(self, hidden_states, tuple(res_list), *args, **kwargs)

            return new_forward

        up_block._parent_unet = unet
        up_block.forward = types.MethodType(make_new_forward(bid, original_forward), up_block)

    return unet


# =========================================================
# Unified API
# =========================================================

def attach_middle_plugin(unet, channels: int = 1280, cond_dim: int = 128):
    return attach_middle_plugin_v5(unet, channels=channels, cond_dim=cond_dim)


def attach_skip_lite_plugins(
    unet,
    block_ids: List[int] = [1, 2],
    cond_dim: int = 128,
    use_final_refiner_on_last: bool = True,
):
    return attach_skip_router_v5(
        unet,
        block_ids=block_ids,
        cond_dim=cond_dim,
        use_final_refiner_on_last=use_final_refiner_on_last,
    )