import importlib.util
import types
from pathlib import Path
from types import ModuleType
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


def _load_module(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _set_non_module_attr(module: nn.Module, name: str, value) -> None:
    if name in module._modules:
        del module._modules[name]
    object.__setattr__(module, name, value)


_PLUGIN_DIR = Path(__file__).resolve().parent / "lite_plugin" / "middle+skip_V5"
_PLUGIN_MOD = _load_module("hypir_middle_skip_v5_plugin", _PLUGIN_DIR / "plugin.py")


def attach_middle_plugin(unet: nn.Module, channels: int = 1280, cond_dim: int = 64) -> nn.Module:
    if hasattr(unet, "middle_plugin_v5"):
        return unet

    middle_plugin = _PLUGIN_MOD.AtmosphericMiddlePlugin(channels=channels, cond_dim=cond_dim)
    middle_plugin.last_middle_cond = None
    middle_plugin.last_a_map = None
    middle_plugin.last_t_map = None
    unet.middle_plugin_v5 = middle_plugin
    unet.middle_plugin = middle_plugin

    original_mid_forward = unet.mid_block.forward

    def mid_forward_with_plugin(self, hidden_states, *args, **kwargs):
        x = original_mid_forward(hidden_states, *args, **kwargs)
        outputs = self._parent_unet.middle_plugin_v5(x, return_dict=True)
        self._parent_unet.middle_plugin_v5.last_middle_cond = outputs["cond"]
        self._parent_unet.middle_plugin_v5.last_a_map = outputs["a_map"]
        self._parent_unet.middle_plugin_v5.last_t_map = outputs["t_map"]
        return outputs["x"]

    _set_non_module_attr(unet.mid_block, "_parent_unet", unet)
    unet.mid_block.forward = types.MethodType(mid_forward_with_plugin, unet.mid_block)
    return unet


def attach_skip_lite_plugins(
    unet: nn.Module,
    block_ids: Iterable[int] = (1, 2),
    cond_dim: int = 64,
) -> nn.Module:
    if hasattr(unet, "skip_router_v5"):
        return unet

    block_ids = list(block_ids)
    channel_map = {
        1: [(1280, 1280), (1280, 1280), (640, 1280)],
        2: [(640, 1280), (640, 640), (320, 640)],
    }

    router_container = nn.ModuleDict()
    for block_id in block_ids:
        if block_id not in channel_map:
            raise ValueError(f"Unsupported skip_lite block id: {block_id}")

        block_plugins = nn.ModuleList()
        for skip_channels, dec_channels in channel_map[block_id]:
            block_plugins.append(
                _PLUGIN_MOD.VeilAwareSkipPlugin(
                    skip_ch=skip_channels,
                    dec_ch=dec_channels,
                    cond_dim=cond_dim,
                    use_middle_cond=True,
                )
            )
        router_container[f"up_{block_id}"] = block_plugins

    unet.skip_router_v5 = router_container
    unet.skip_lite_plugins = router_container

    for block_id in block_ids:
        up_block = unet.up_blocks[block_id]
        _set_non_module_attr(up_block, "_parent_unet", unet)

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
            *,
            _block_id=block_id,
        ):
            if cross_attention_kwargs is not None and cross_attention_kwargs.get("scale", None) is not None:
                pass

            is_freeu_enabled = (
                getattr(self, "s1", None)
                and getattr(self, "s2", None)
                and getattr(self, "b1", None)
                and getattr(self, "b2", None)
            )

            plugins = self._parent_unet.skip_router_v5[f"up_{_block_id}"]
            middle_cond = None
            if hasattr(self._parent_unet, "middle_plugin_v5"):
                middle_cond = self._parent_unet.middle_plugin_v5.last_middle_cond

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

                res_hidden_states = plugins[idx](
                    skip=res_hidden_states,
                    dec=dec_hidden_states,
                    middle_cond=middle_cond,
                    return_dict=False,
                )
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

        up_block.forward = types.MethodType(forward, up_block)

    return unet
