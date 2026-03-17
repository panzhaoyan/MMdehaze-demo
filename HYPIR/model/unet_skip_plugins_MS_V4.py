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


_PLUGIN_DIR = Path(__file__).resolve().parent / "lite_plugin" / "middle+skip_V4"
_MIDDLE_MOD = _load_module("hypir_middle_skip_v4_middle", _PLUGIN_DIR / "middle_V1.py")
_SKIP_MOD = _load_module("hypir_middle_skip_v4_skip", _PLUGIN_DIR / "skip_V1.py")


def _set_non_module_attr(module: nn.Module, name: str, value) -> None:
    # Avoid registering parent UNet references as child modules, which creates
    # a recursive module graph and breaks state_dict/load_state_dict traversal.
    if name in module._modules:
        del module._modules[name]
    object.__setattr__(module, name, value)


def attach_middle_plugin(unet: nn.Module, channels: int = 1280, cond_dim: int = 128) -> nn.Module:
    if hasattr(unet, "middle_plugin_v5"):
        return unet

    unet = _MIDDLE_MOD.attach_middle_plugin(unet, channels=channels, cond_dim=cond_dim)
    if hasattr(unet, "mid_block") and hasattr(unet.mid_block, "_parent_unet"):
        _set_non_module_attr(unet.mid_block, "_parent_unet", unet)
    if hasattr(unet, "middle_plugin_v5"):
        # Backward-compatible alias used by the trainer/enhancer chain.
        unet.middle_plugin = unet.middle_plugin_v5
    return unet


def attach_skip_lite_plugins(
    unet: nn.Module,
    block_ids: Iterable[int] = (1, 2),
    cond_dim: int = 128,
    use_final_refiner_on_last: bool = True,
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

        block_routers = nn.ModuleList()
        pairs = channel_map[block_id]
        for idx, (skip_channels, dec_channels) in enumerate(pairs):
            use_final = use_final_refiner_on_last and (block_id == block_ids[-1]) and (idx == len(pairs) - 1)
            block_routers.append(
                _SKIP_MOD.DegradationAwareSkipRouterV5(
                    skip_channels=skip_channels,
                    dec_channels=dec_channels,
                    cond_dim=cond_dim,
                    use_final_refiner=use_final,
                )
            )
        router_container[f"up_{block_id}"] = block_routers

    unet.skip_router_v5 = router_container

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

            routers = self._parent_unet.skip_router_v5[f"up_{_block_id}"]
            cond_vec = None
            cond_map = None
            if hasattr(self._parent_unet, "middle_plugin_v5"):
                cond_vec = self._parent_unet.middle_plugin_v5.last_cond_vec
                cond_map = self._parent_unet.middle_plugin_v5.last_cond_map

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

                res_hidden_states = routers[idx](
                    skip=res_hidden_states,
                    dec=dec_hidden_states,
                    cond_vec=cond_vec,
                    cond_map=cond_map,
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

    if hasattr(unet, "skip_router_v5"):
        unet.skip_lite_plugins = unet.skip_router_v5
    return unet
