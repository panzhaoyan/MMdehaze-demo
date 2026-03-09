#!/usr/bin/env python3
"""
HYPIR RTTS数据集推理脚本
用于对RTTS数据集进行去雾推理
"""

import argparse
import os
import sys
from pathlib import Path
from time import time

from accelerate.utils import set_seed
from PIL import Image
from torchvision import transforms

# 添加HYPIR模块路径
sys.path.append('/home/hello/wyn/paper/project/HYPIR')

from HYPIR.enhancer.sd2 import SD2Enhancer
from HYPIR.utils.captioner import EmptyCaptioner, FixedCaptioner


def parse_args():
    parser = argparse.ArgumentParser(description='HYPIR RTTS数据集推理')
    parser.add_argument("--base_model_path", type=str, 
                        default="stabilityai/stable-diffusion-2-1-base",
                        help="基础模型路径")
    parser.add_argument("--weight_path", type=str, 
                        default="/home/hello/wyn/paper/project/HYPIR/HYPIR_sd2.pth",
                        help="HYPIR模型权重路径")
    parser.add_argument("--model_t", type=int, default=200,
                        help="模型输入时间步")
    parser.add_argument("--coeff_t", type=int, default=200,
                        help="用于计算从噪声到数据转换系数的时间步")
    parser.add_argument("--lora_rank", type=int, default=256,
                        help="LoRA模块的秩")
    parser.add_argument("--lora_modules", type=str, 
                        default="to_k,to_q,to_v,to_out.0,conv,conv1,conv2,conv_shortcut,conv_out,proj_in,proj_out,ff.net.2,ff.net.0.proj",
                        help="LoRA模块名称列表，用逗号分隔")
    parser.add_argument("--patch_size", type=int, default=512,
                        help="处理补丁的大小")
    parser.add_argument("--stride", type=int, default=256,
                        help="补丁的步长")
    parser.add_argument("--rtts_dir", type=str, 
                        default="/home/hello/wyn/paper/project/HYPIR/../../dataset/RTTS",
                        help="RTTS数据集目录")
    parser.add_argument("--scale_by", type=str, default="factor", 
                        choices=["factor", "longest_side"],
                        help="缩放输入图像的方法")
    parser.add_argument("--upscale", type=int, default=1,
                        help="上采样因子")
    parser.add_argument("--target_longest_side", type=int, default=None,
                        help="如果scale_by设置为longest_side，则设置目标最长边")
    parser.add_argument("--captioner", type=str, choices=["empty", "fixed"], 
                        default="fixed",
                        help="使用的描述器")
    parser.add_argument("--fixed_caption", type=str, 
                        default="a clear and sharp image without haze or fog",
                        help="如果captioner设置为fixed，则使用固定描述")
    parser.add_argument("--output_dir", type=str, 
                        default="/home/hello/wyn/paper/project/HYPIR/rtts_results",
                        help="保存结果的目录")
    parser.add_argument("--seed", type=int, default=231,
                        help="随机种子")
    parser.add_argument("--device", type=str, default="cuda",
                        help="运行模型的设备")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="批处理大小")
    parser.add_argument("--max_images", type=int, default=None,
                        help="最大处理图像数量，None表示处理所有图像")
    args = parser.parse_args()
    return args


def get_image_list(rtts_dir, max_images=None):
    """获取RTTS数据集中的图像列表"""
    jpeg_dir = Path(rtts_dir) / "JPEGImages"
    if not jpeg_dir.exists():
        raise FileNotFoundError(f"RTTS JPEGImages目录不存在: {jpeg_dir}")
    
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = []
    
    for file in jpeg_dir.iterdir():
        if file.suffix.lower() in image_extensions:
            images.append(file)
    
    images.sort(key=lambda x: x.name)
    
    if max_images is not None:
        images = images[:max_images]
    
    return images


def main():
    args = parse_args()
    set_seed(args.seed)
    
    print("=" * 60)
    print("HYPIR RTTS数据集推理")
    print("=" * 60)
    
    # 初始化模型
    print("正在初始化HYPIR模型...")
    model = SD2Enhancer(
        base_model_path=args.base_model_path,
        weight_path=args.weight_path,
        lora_modules=args.lora_modules.split(","),
        lora_rank=args.lora_rank,
        model_t=args.model_t,
        coeff_t=args.coeff_t,
        device=args.device,
    )
    
    load_start = time()
    model.init_models()
    print(f"模型加载完成，耗时: {time() - load_start:.2f} 秒")
    
    # 获取图像列表
    print("正在扫描RTTS数据集...")
    images = get_image_list(args.rtts_dir, args.max_images)
    print(f"找到 {len(images)} 张图像")
    
    if len(images) == 0:
        print("错误：未找到任何图像文件")
        return
    
    # 设置输出目录
    output_dir = Path(args.output_dir)
    result_dir = output_dir / "result"
    prompt_dir = output_dir / "prompt"
    result_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化描述器
    if args.captioner == "empty":
        captioner = EmptyCaptioner(args.device)
    elif args.captioner == "fixed":
        captioner = FixedCaptioner(args.device, args.fixed_caption)
    
    to_tensor = transforms.ToTensor()
    
    # 开始推理
    print("开始推理...")
    total_start = time()
    
    for i, image_path in enumerate(images):
        print(f"[{i+1}/{len(images)}] 处理: {image_path.name}")
        
        # 设置输出路径
        result_path = result_dir / f"{image_path.stem}_enhanced.png"
        prompt_path = prompt_dir / f"{image_path.stem}_prompt.txt"
        
        try:
            # 加载图像
            lq_pil = Image.open(image_path).convert("RGB")
            lq_tensor = to_tensor(lq_pil).unsqueeze(0)
            
            # 生成描述
            prompt = captioner(lq_pil)
            with open(prompt_path, "w", encoding="utf-8") as fp:
                fp.write(prompt)
            
            # 推理
            inference_start = time()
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
            inference_time = time() - inference_start
            
            # 保存结果
            result.save(result_path)
            print(f"  完成，耗时: {inference_time:.2f} 秒")
            print(f"  描述: {prompt}")
            
        except Exception as e:
            print(f"  错误: {str(e)}")
            continue
    
    total_time = time() - total_start
    print("=" * 60)
    print(f"推理完成！")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均每张图像: {total_time/len(images):.2f} 秒")
    print(f"结果保存在: {result_dir}")
    print(f"描述保存在: {prompt_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

