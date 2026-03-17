import argparse
import os
from pathlib import Path
from time import time

from accelerate.utils import set_seed
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms

from HYPIR.enhancer.sd2_MSD_V1 import SD2EnhancerMSDV1
from HYPIR.utils.captioner import EmptyCaptioner, FixedCaptioner


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="/home/zypan/hypir/configs/sd2_train_reside_paired_4x_MSD_V1.yaml",
        help="Training config yaml. Shared model args will default to values from this file.",
    )
    parser.add_argument("--base_model_type", type=str, default=None, choices=["sd2"])
    parser.add_argument("--base_model_path", type=str, default=None)
    parser.add_argument("--model_t", type=int, default=None)
    parser.add_argument("--coeff_t", type=int, default=None)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_modules", type=str, default=None)
    parser.add_argument(
        "--weight_path",
        type=str,
        default="/data1/zypan/MMdehaze/workdir/outputdir_MSD_V1/checkpoint-2000/state_dict.pth",
    )
    parser.add_argument("--use_middle_plugin", action="store_true")
    parser.add_argument("--use_skip_lite", action="store_true")
    parser.add_argument("--use_decoder_plugin", action="store_true")
    parser.add_argument("--skip_lite_block_ids", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--lq_dir", type=str, default="/data1/zypan/MMdehaze/data/RTTS/JPEGImages")
    parser.add_argument("--scale_by", type=str, default="factor", choices=["factor", "longest_side"])
    parser.add_argument("--upscale", type=int, default=1)
    parser.add_argument("--target_longest_side", type=int, default=None)
    parser.add_argument("--txt_dir", type=str, default=None)
    parser.add_argument("--captioner", type=str, choices=["empty", "fixed"], default="empty")
    parser.add_argument("--fixed_caption", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--modelscope_cache_dir", type=str, default="./model_cache")
    args = parser.parse_args()

    config = OmegaConf.load(args.config) if args.config else OmegaConf.create()
    args.base_model_type = args.base_model_type or getattr(config, "base_model_type", None)
    args.base_model_path = args.base_model_path or getattr(config, "base_model_path", None)
    args.model_t = args.model_t if args.model_t is not None else getattr(config, "model_t", None)
    return finalize_args(args, config)


def finalize_args(args, config):
    args.coeff_t = args.coeff_t if args.coeff_t is not None else getattr(config, "coeff_t", None)
    args.lora_rank = args.lora_rank if args.lora_rank is not None else getattr(config, "lora_rank", None)

    if args.lora_modules is None:
        cfg_lora_modules = getattr(config, "lora_modules", None)
        if cfg_lora_modules is not None:
            args.lora_modules = ",".join(cfg_lora_modules)

    args.use_middle_plugin = args.use_middle_plugin or bool(getattr(config, "use_middle_plugin", False))
    args.use_skip_lite = args.use_skip_lite or bool(getattr(config, "use_skip_lite", False))
    args.use_decoder_plugin = args.use_decoder_plugin or bool(getattr(config, "use_decoder_plugin", False))
    if args.skip_lite_block_ids == [1, 2]:
        cfg_block_ids = getattr(config, "skip_lite_block_ids", None)
        if cfg_block_ids is not None:
            args.skip_lite_block_ids = list(cfg_block_ids)
    args.seed = args.seed if args.seed is not None else getattr(config, "seed", 231)
    if args.output_dir is None:
        checkpoint_name = Path(args.weight_path).parent.name
        args.output_dir = f"/data1/zypan/MMdehaze/result/MSD_V1_{checkpoint_name}"

    missing = [
        name
        for name in ["base_model_type", "base_model_path", "model_t", "coeff_t", "lora_rank", "lora_modules"]
        if getattr(args, name) in (None, "")
    ]
    if missing:
        raise ValueError(f"Missing required arguments after loading config: {', '.join('--' + name for name in missing)}")

    return args


def download_from_modelscope(model_id: str, cache_dir: str) -> str:
    from modelscope.hub.snapshot_download import snapshot_download

    local_dir = os.path.join(cache_dir, model_id.replace("/", "_"))
    if os.path.exists(local_dir):
        print(f"Model already exists at {local_dir}, using cached version.")
        return local_dir

    print(f"Downloading model {model_id} from ModelScope to {cache_dir}...")
    local_dir = snapshot_download(model_id, cache_dir=cache_dir, revision="master")
    print(f"Model downloaded to {local_dir}")
    return local_dir


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)

    base_model_path = args.base_model_path
    if base_model_path.startswith("AI-ModelScope/"):
        base_model_path = download_from_modelscope(base_model_path, args.modelscope_cache_dir)
    elif not os.path.isdir(base_model_path):
        print(f"Warning: {base_model_path} is not a local directory.")
        print("Please provide either a local path or a ModelScope model ID.")
        raise SystemExit(1)

    if args.base_model_type == "sd2":
        model = SD2EnhancerMSDV1(
            base_model_path=base_model_path,
            weight_path=args.weight_path,
            lora_modules=args.lora_modules.split(","),
            lora_rank=args.lora_rank,
            model_t=args.model_t,
            coeff_t=args.coeff_t,
            device=args.device,
            use_middle_plugin=args.use_middle_plugin,
            use_skip_lite=args.use_skip_lite,
            use_decoder_plugin=args.use_decoder_plugin,
            skip_lite_block_ids=args.skip_lite_block_ids,
        )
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
    for root, _, files in os.walk(input_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                images.append(Path(root) / file)
    images.sort(key=lambda x: str(x.relative_to(input_dir)))
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError(f"--max_images must be positive, got {args.max_images}")
        images = images[:args.max_images]
    print(f"Found {len(images)} images in {input_dir}.")

    if args.txt_dir is None:
        if args.captioner == "empty":
            captioner = EmptyCaptioner(args.device)
        elif args.captioner == "fixed":
            if args.fixed_caption is None:
                raise ValueError("Fixed caption must be provided when 'captioner' is set to 'fixed'.")
            captioner = FixedCaptioner(args.device, args.fixed_caption)
        else:
            raise ValueError("Unsupported captioner. Use 'empty' or 'fixed'.")

    to_tensor = transforms.ToTensor()
    result_dir = output_dir / "result"
    prompt_dir = output_dir / "prompt"
    txt_dir = Path(args.txt_dir) if args.txt_dir is not None else None

    for file_path in images:
        print(f"Process file: \033[92m{os.path.basename(file_path)}\033[0m")

        relative_path = file_path.relative_to(input_dir)
        result_path = result_dir / relative_path.with_suffix(".png")
        result_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path = prompt_dir / relative_path.with_suffix(".txt")
        prompt_path.parent.mkdir(parents=True, exist_ok=True)

        lq_pil = Image.open(file_path).convert("RGB")
        lq_tensor = to_tensor(lq_pil).unsqueeze(0)

        if txt_dir is not None:
            with open(txt_dir / relative_path.with_suffix(".txt"), "r") as fp:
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
