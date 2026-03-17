import torch
from diffusers import DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from transformers import CLIPTextModel, CLIPTokenizer

from HYPIR.enhancer.base import BaseEnhancer
from HYPIR.model.unet_skip_plugins_MSD_V1 import (
    attach_decoder_plugin,
    attach_middle_plugin,
    attach_skip_lite_plugins,
)


class SD2EnhancerMSDV1(BaseEnhancer):

    def init_scheduler(self):
        self.scheduler = DDPMScheduler.from_pretrained(self.base_model_path, subfolder="scheduler")

    def init_text_models(self):
        self.tokenizer = CLIPTokenizer.from_pretrained(self.base_model_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.base_model_path, subfolder="text_encoder", torch_dtype=self.weight_dtype
        ).to(self.device)
        self.text_encoder.eval().requires_grad_(False)

    def init_generator(self):
        self.G: UNet2DConditionModel = UNet2DConditionModel.from_pretrained(
            self.base_model_path, subfolder="unet", torch_dtype=self.weight_dtype
        ).to(self.device)

        if getattr(self, "use_middle_plugin", False):
            self.G = attach_middle_plugin(self.G, channels=1280)
            self.G.middle_plugin.to(device=self.device, dtype=self.weight_dtype)
        if getattr(self, "use_skip_lite", False):
            self.G = attach_skip_lite_plugins(self.G, block_ids=getattr(self, "skip_lite_block_ids", [1, 2]))
            self.G.skip_lite_plugins.to(device=self.device, dtype=self.weight_dtype)
        if getattr(self, "use_decoder_plugin", False):
            self.G = attach_decoder_plugin(self.G, channels=320)
            self.G.decoder_plugin.to(device=self.device, dtype=self.weight_dtype)

        G_lora_cfg = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_rank,
            init_lora_weights="gaussian",
            target_modules=self.lora_modules,
        )
        self.G.add_adapter(G_lora_cfg)

        print(f"Load model weights from {self.weight_path}")
        state_dict = torch.load(self.weight_path, map_location="cpu", weights_only=False)
        self.G.load_state_dict(state_dict, strict=False)

        if getattr(self, "use_middle_plugin", False):
            self.G.middle_plugin.to(device=self.device, dtype=self.weight_dtype)
        if getattr(self, "use_skip_lite", False):
            self.G.skip_lite_plugins.to(device=self.device, dtype=self.weight_dtype)
        if getattr(self, "use_decoder_plugin", False):
            self.G.decoder_plugin.to(device=self.device, dtype=self.weight_dtype)

        input_keys = set(state_dict.keys())
        required_keys = {
            k
            for k, _ in self.G.named_parameters()
            if "lora" in k or "skip_lite" in k or "skip_router" in k or "middle_plugin" in k or "decoder_plugin" in k
        }
        missing = required_keys - input_keys
        unexpected = input_keys - required_keys
        assert required_keys == input_keys, f"Missing: {missing}, Unexpected: {unexpected}"

        self.G.eval().requires_grad_(False)

    def prepare_inputs(self, batch_size, prompt):
        txt_ids = self.tokenizer(
            [prompt] * batch_size,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids
        text_embed = self.text_encoder(txt_ids.to(self.device))[0]
        self.inputs = {
            "c_txt": {"text_embed": text_embed},
            "timesteps": torch.full((batch_size,), self.model_t, dtype=torch.long, device=self.device),
        }

    def forward_generator(self, z_lq):
        z_in = z_lq * self.vae.config.scaling_factor
        eps = self.G(
            z_in,
            self.inputs["timesteps"],
            encoder_hidden_states=self.inputs["c_txt"]["text_embed"],
        ).sample
        z = self.scheduler.step(eps, self.coeff_t, z_in).pred_original_sample
        return z / self.vae.config.scaling_factor
