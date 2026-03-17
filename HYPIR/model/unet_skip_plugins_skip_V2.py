import types
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from HYPIR.model.lite_plugin.middle_plugin_lite import DemoMiddleV1
from HYPIR.model.lite_plugin.skip_lite_V2 import DemoPro5LiteV1Tiny


def _build_skip_plugin(c_skip: int, c_dec: int) -> nn.Module:
    return DemoPro5LiteV1Tiny(c_skip=c_skip, c_dec=c_dec)


def _build_middle_plugin(channels: int) -> nn.Module:
    return DemoMiddleV1(channels=channels)


class MidBlockWithPlugin(nn.Module):
    def __init__(self, mid_block: nn.Module, plugin: nn.Module):
        super().__init__()
        self.mid_block = mid_block
        self.middle_plugin = plugin
        self.last_middle_aux = None
        self.last_middle_cond = None

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        hidden_states = self.mid_block(hidden_states, *args, **kwargs)
        hidden_states, cond, aux = self.middle_plugin(hidden_states)
        self.last_middle_cond = cond
        self.last_middle_aux = aux
        return hidden_states


def _patch_cross_attn_upblock(block: nn.Module, plugin: nn.Module) -> None:
    if getattr(block, "_skip_lite_patched", False):
        return

    def forward(
        self,
        hidden_states: torch.Tensor,
        res_hidden_states_tuple,
        temb=None,
        encoder_hidden_states=None,
        cross_attention_kwargs=None,
        upsample_size=None,
        attention_mask=None,
        encoder_attention_mask=None,
    ):
        if cross_attention_kwargs is not None and cross_attention_kwargs.get("scale", None) is not None:
            pass

        is_freeu_enabled = (
            getattr(self, "s1", None)
            and getattr(self, "s2", None)
            and getattr(self, "b1", None)
            and getattr(self, "b2", None)
        )

        for idx, (resnet, attn) in enumerate(zip(self.resnets, self.attentions)):
            res_hidden_states = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]

            if is_freeu_enabled:
                from diffusers.utils.torch_utils import apply_freeu

                hidden_states, res_hidden_states = apply_freeu(
                    self.resolution_idx,
                    hidden_states,
                    res_hidden_states,
                    s1=self.s1,
                    s2=self.s2,
                    b1=self.b1,
                    b2=self.b2,
                )

            dec_hidden_states = hidden_states
            if dec_hidden_states.shape[-2:] != res_hidden_states.shape[-2:]:
                dec_hidden_states = F.interpolate(
                    dec_hidden_states,
                    size=res_hidden_states.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            res_hidden_states, _ = self.skip_lite[idx](res_hidden_states, dec_hidden_states)
            hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)

            if torch.is_grad_enabled() and self.gradient_checkpointing:
                from diffusers.utils import is_torch_version

                def create_custom_forward(module, return_dict=None):
                    def custom_forward(*inputs):
                        if return_dict is not None:
                            return module(*inputs, return_dict=return_dict)
                        return module(*inputs)

                    return custom_forward

                ckpt_kwargs = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                hidden_states = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(resnet),
                    hidden_states,
                    temb,
                    **ckpt_kwargs,
                )
                hidden_states = attn(
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    cross_attention_kwargs=cross_attention_kwargs,
                    attention_mask=attention_mask,
                    encoder_attention_mask=encoder_attention_mask,
                    return_dict=False,
                )[0]
            else:
                hidden_states = resnet(hidden_states, temb)
                hidden_states = attn(
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    cross_attention_kwargs=cross_attention_kwargs,
                    attention_mask=attention_mask,
                    encoder_attention_mask=encoder_attention_mask,
                    return_dict=False,
                )[0]

        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states, upsample_size)

        return hidden_states

    block.skip_lite = plugin
    block.forward = types.MethodType(forward, block)
    block._skip_lite_patched = True


def attach_skip_lite_plugins(unet: nn.Module, block_ids: Iterable[int] = (1, 2)) -> nn.Module:
    block_ids = list(block_ids)
    plugin_map = nn.ModuleDict()

    # Per-resnet channel layout inferred from SD2 base UNet:
    # up_blocks[1]: [(1280,1280), (1280,1280), (640,1280)]
    # up_blocks[2]: [(640,1280), (640,640), (320,640)]
    channel_map = {
        1: [(1280, 1280), (1280, 1280), (640, 1280)],
        2: [(640, 1280), (640, 640), (320, 640)],
    }

    for block_id in block_ids:
        if block_id not in channel_map:
            raise ValueError(f"Unsupported skip_lite block id: {block_id}")
        plugin_map[str(block_id)] = nn.ModuleList(
            [_build_skip_plugin(c_skip=c_skip, c_dec=c_dec) for c_skip, c_dec in channel_map[block_id]]
        )

    unet.skip_lite_plugins = plugin_map

    for block_id in block_ids:
        _patch_cross_attn_upblock(unet.up_blocks[block_id], unet.skip_lite_plugins[str(block_id)])

    return unet


def attach_middle_plugin(unet: nn.Module, channels: int = 1280) -> nn.Module:
    if isinstance(unet.mid_block, MidBlockWithPlugin):
        return unet

    unet.middle_plugin = _build_middle_plugin(channels=channels)
    unet.mid_block = MidBlockWithPlugin(unet.mid_block, unet.middle_plugin)
    return unet
