import argparse
import os
import tempfile
from pathlib import Path
from time import time

from accelerate.utils import set_seed
from PIL import Image
import torch
from torchvision import transforms

from HYPIR.enhancer.sd2 import SD2Enhancer
from HYPIR.utils.captioner import EmptyCaptioner, FixedCaptioner


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_type", type=str, required=True, choices=["sd2"],
                        help="Type of the base model. Currently only 'sd2' is supported.")
    parser.add_argument("--base_model_path", type=str, required=True,
                        help="Path to the base model directory, or model ID for ModelScope (AI-ModelScope/stable-diffusion-2-1-base).")
    parser.add_argument("--model_t", type=int, required=True,
                        help="Model input timestep.")
    parser.add_argument("--coeff_t", type=int, required=True,
                        help="Timestep used to calculate the conversion coefficients from noise to data.")
    parser.add_argument("--lora_rank", type=int, required=True,
                        help="Rank of the LoRA modules.")
    parser.add_argument("--lora_modules", type=str, required=True,
                        help="Comma-separated list of LoRA module names.")
    parser.add_argument("--weight_path", type=str, required=True,
                        help="Path to the LoRA weight file.")
    parser.add_argument("--use_middle_plugin", action="store_true",
                        help="Enable middle_plugin_lite after the UNet mid_block during inference.")
    parser.add_argument("--use_skip_lite", action="store_true",
                        help="Enable skip_lite plugins on up_blocks[1] and up_blocks[2] during inference.")
    parser.add_argument("--skip_lite_block_ids", type=int, nargs="+", default=[1, 2],
                        help="UNet up block ids to attach skip_lite plugins to.")
    parser.add_argument("--patch_size", type=int, default=512,
                        help="Size of the patches to process.")
    parser.add_argument("--stride", type=int, default=256,
                        help="Stride for the patches.")
    parser.add_argument("--lq_dir", type=str, required=True,
                        help="Directory containing low-quality images. Support nested directories.")
    parser.add_argument("--scale_by", type=str, default="factor", choices=["factor", "longest_side"],
                        help=(
                            "Method to scale the input images. "
                            "'factor' scales by a fixed factor, 'longest_side' scales by the longest side (to a fixed size)."
                        ))
    parser.add_argument("--upscale", type=int, default=4,
                        help="Upscaling factor.")
    parser.add_argument("--target_longest_side", type=int, default=None,
                        help="Target longest side for scaling if 'scale_by' is set to 'longest_side'.")
    parser.add_argument("--txt_dir", type=str, default=None,
                        help=(
                            "Directory containing text prompts for images. "
                            "The structure of the directory should match the structure of 'lq_dir'. "
                            "e.g. if image path is 'lq_dir/a/b/c.png', then the prompt should be in 'txt_dir/a/b/c.txt'. "
                            "If txt_dir is None, will use captioner."
                        ))
    parser.add_argument("--captioner", type=str, choices=["empty", "fixed"], default=None,
                        help="Captioner to use. 'empty' for no captions, 'fixed' for a fixed caption.")
    parser.add_argument("--fixed_caption", type=str, default=None,
                        help="Fixed caption to use if 'captioner' is set to 'fixed'.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the results.")
    parser.add_argument("--seed", type=int, default=231,
                        help="Random seed.")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run the model on (e.g., 'cuda', 'cpu').")
    parser.add_argument("--modelscope_cache_dir", type=str, default="./model_cache",
                        help="Cache directory for ModelScope downloads.")
    parser.add_argument("--vae_only", action="store_true",
                        help="Only run VAE encode/decode and skip UNet denoising.")
    args = parser.parse_args()
    return args


def download_from_modelscope(model_id: str, cache_dir: str) -> str:
    """Download model from ModelScope if not already cached, return local path."""
    from modelscope.hub.snapshot_download import snapshot_download

    # Check if already downloaded
    local_dir = os.path.join(cache_dir, model_id.replace("/", "_"))
    if os.path.exists(local_dir):
        print(f"Model already exists at {local_dir}, using cached version.")
        return local_dir

    print(f"Downloading model {model_id} from ModelScope to {cache_dir}...")
    local_dir = snapshot_download(
        model_id,
        cache_dir=cache_dir,
        revision='master'
    )
    print(f"Model downloaded to {local_dir}")
    return local_dir


def prepare_legacy_weight_path(weight_path: str) -> str:
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=False)
    if not isinstance(state_dict, dict) or not state_dict:
        return weight_path

    legacy_prefix = "_internal_unet."
    if not any(isinstance(k, str) and k.startswith(legacy_prefix) for k in state_dict.keys()):
        return weight_path

    converted_state_dict = {}
    for key, value in state_dict.items():
        if isinstance(key, str) and key.startswith(legacy_prefix):
            converted_state_dict[key[len(legacy_prefix):]] = value
        else:
            converted_state_dict[key] = value

    tmp_dir = Path(tempfile.gettempdir()) / "hypir_legacy_weights"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    converted_path = tmp_dir / f"{Path(weight_path).stem}_converted.pth"
    torch.save(converted_state_dict, converted_path)
    print(f"Converted legacy weight keys: {converted_path}")
    return str(converted_path)


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    args.weight_path = prepare_legacy_weight_path(args.weight_path)

    # Handle ModelScope model download
    base_model_path = args.base_model_path
    if base_model_path.startswith("AI-ModelScope/"):
        # This is a ModelScope model ID, download it first
        base_model_path = download_from_modelscope(base_model_path, args.modelscope_cache_dir)
    elif not os.path.isdir(base_model_path):
        # If it's not a local path and not a ModelScope ID, assume it's a HuggingFace model ID
        print(f"Warning: {base_model_path} is not a local directory.")
        print("Please provide either a local path or a ModelScope model ID (e.g., AI-ModelScope/stable-diffusion-2-1-base)")
        exit(1)

    if args.base_model_type == "sd2":
        model = SD2Enhancer(
            base_model_path=base_model_path,
            weight_path=args.weight_path,
            lora_modules=args.lora_modules.split(","),
            lora_rank=args.lora_rank,
            model_t=args.model_t,
            coeff_t=args.coeff_t,
            device=args.device,
            use_middle_plugin=args.use_middle_plugin,
            use_skip_lite=args.use_skip_lite,
            skip_lite_block_ids=args.skip_lite_block_ids,
        )
        model.vae_only = args.vae_only
        print("Start loading models")
        load_start = time()
        model.init_models()
        print(f"Models loaded in {time() - load_start:.2f} seconds.")
    else:
        raise ValueError(f"Unsupported model type: {args.base_model_type}")

    input_dir = Path(args.lq_dir)
    output_dir = Path(args.output_dir)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                full_path = Path(root) / file
                images.append(full_path)
    images.sort(key=lambda x: str(x.relative_to(input_dir)))
    print(f"Found {len(images)} images in {input_dir}.")

    if args.txt_dir is None:
        if args.captioner is None:
            raise ValueError("Either 'txt_dir' or 'captioner' must be specified.")
        elif args.captioner == "empty":
            captioner = EmptyCaptioner(args.device)
        elif args.captioner == "fixed":
            if args.fixed_caption is None:
                raise ValueError("Fixed caption must be provided when 'captioner' is set to 'fixed'.")
            captioner = FixedCaptioner(args.device, args.fixed_caption)

    to_tensor = transforms.ToTensor()

    result_dir = output_dir / "result"
    prompt_dir = output_dir / "prompt"
    for file_path in images:
        print(f"Process file: \033[92m{os.path.basename(file_path)}\033[0m")

        relative_path = file_path.relative_to(input_dir)
        result_path = result_dir / relative_path.with_suffix(".png")
        result_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path = prompt_dir / relative_path.with_suffix(".txt")
        prompt_path.parent.mkdir(parents=True, exist_ok=True)

        lq_pil = Image.open(file_path).convert("RGB")
        lq_tensor = to_tensor(lq_pil).unsqueeze(0)

        if args.txt_dir is not None:
            with open(args.txt_dir / relative_path.with_suffix(".txt"), "r") as fp:
                prompt = fp.read().strip()
        else:
            prompt = captioner(lq_pil)
        with open(prompt_path, "w") as fp:
            fp.write(prompt)
        print(f"Prompt: \033[94m{prompt}\033[0m")

        result = model.enhance(
            lq=lq_tensor,
            prompt=prompt,
            scale_by=args.scale_by,
            upscale=args.upscale,
            target_longest_side=args.target_longest_side,
            patch_size=args.patch_size,
            stride=args.stride,
            return_type="pil",
        )[0]
        result.save(result_path)
    print(f"Done. \033[92mEnjoy your results in {result_dir}.\033[0m")
