"""
使用 Qwen3-VL-8B-Instruct 模型生成从 RESIDE-hazy 到 RESIDE-clear-sr 的图像生成指导提示词

模型下载: https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct
保存路径: /data/wyn/huggingface_cache/AI-ModelScope/

输入:
    - /data/wyn/new_learning/RESIDE-hazy/ (雾图)
    - /data/wyn/new_learning/RESIDE-clear-sr/result/ (清晰图)

输出:
    - prompts.jsonl: 每行包含原始文件名和生成的提示词
"""

import os
import glob
import base64
import torch
from pathlib import Path
from PIL import Image
import argparse
import time

# ModelScope 相关
try:
    import modelscope
    from modelscope.hub.snapshot_download import snapshot_download
except ImportError:
    print("错误：请先安装 ModelScope 库")
    print("安装命令: pip install modelscope")
    exit(1)

# Transformers 相关 - Qwen3-VL
try:
    from transformers import Qwen3VLProcessor, Qwen3VLForConditionalGeneration
except ImportError:
    print("错误：请先安装 transformers 库（需要支持 Qwen3-VL）")
    print("安装命令: pip install transformers>=4.40.0")
    exit(1)

# ============== 配置 ==============
# 模型缓存目录
MODEL_CACHE_DIR = "/data/wyn/huggingface_cache/AI-ModelScope"
# 模型名称 - Qwen3-VL-8B-Instruct 视觉模型
VISION_MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

# 数据路径
HAZY_IMAGE_DIR = "/data/wyn/new_learning/RESIDE-hazy"
CLEAR_IMAGE_DIR = "/data/wyn/new_learning/RESIDE-clear-sr/result"

# 输出路径
OUTPUT_DIR = "/data/wyn/new_learning/RESIDE-prompt"

# 处理配置
BATCH_SIZE = 1  # 视觉模型通常需要较小批次
MAX_RETRIES = 3


def download_model():
    """从 ModelScope 下载模型"""
    print("=" * 60)
    print("检查并下载模型...")
    print("=" * 60)
    
    try:
        # 检查模型是否已下载
        model_dir = os.path.join(MODEL_CACHE_DIR, VISION_MODEL_NAME.replace("/", "--"))
        if os.path.exists(model_dir):
            print(f"模型已存在于: {model_dir}")
            return model_dir
        
        print(f"从 ModelScope 下载模型: {VISION_MODEL_NAME}")
        model_dir = snapshot_download(
            VISION_MODEL_NAME,
            cache_dir=MODEL_CACHE_DIR,
            revision='master'
        )
        print(f"模型下载完成，保存路径: {model_dir}")
        return model_dir
        
    except Exception as e:
        print(f"模型下载失败: {e}")
        raise


def load_model(model_dir):
    """加载模型和处理器"""
    print("=" * 60)
    print("加载模型...")
    print("=" * 60)
    
    try:
        processor = Qwen3VLProcessor.from_pretrained(model_dir, trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        print("模型加载完成!")
        return processor, model
        
    except Exception as e:
        print(f"模型加载失败: {e}")
        raise


def load_image_as_base64(image_path):
    """将图像转换为 base64 编码"""
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
        return base64.b64encode(image_data).decode('utf-8')
    except Exception as e:
        print(f"读取图像失败 {image_path}: {e}")
        return None


def get_image_pairs(hazy_dir, clear_dir):
    """获取雾图和清晰图的配对"""
    print("=" * 60)
    print("扫描图像文件...")
    print("=" * 60)
    
    # 获取所有雾图
    hazy_images = {}
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
        for img_path in glob.glob(os.path.join(hazy_dir, ext)):
            basename = os.path.basename(img_path)
            hazy_images[basename] = img_path
    
    # 获取所有清晰图
    clear_images = {}
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
        for img_path in glob.glob(os.path.join(clear_dir, ext)):
            basename = os.path.basename(img_path)
            clear_images[basename] = img_path
    
    # 匹配配对
    pairs = []
    for basename, hazy_path in hazy_images.items():
        if basename in clear_images:
            pairs.append({
                'name': basename,
                'hazy_path': hazy_path,
                'clear_path': clear_images[basename]
            })
    
    print(f"找到 {len(pairs)} 对匹配的图像")
    return pairs


def generate_prompt(processor, model, hazy_path, clear_path, max_retries=MAX_RETRIES):
    """使用 Qwen3-VL 模型生成提示词"""
    
    # 构建提示词
    prompt_template = """请分析这两张图像：\n
    第一张是雾图（输入），第二张是去雾后的清晰图（目标输出）。\n
    请生成一个简短精确的图像生成提示词，用于指导AI模型将类似的雾图转换为清晰图。\n
    请从以下角度描述：\n
    1. 需要去除的雾气特征\n
    2. 需要增强的细节和纹理\n
    3. 色彩和对比度的变化\n
    4. 整体画质提升\n
    请用英文输出一个简洁的提示词（不超过100词）。"""
    
    for attempt in range(max_retries):
        try:
            # 加载图像
            hazy_image = Image.open(hazy_path).convert('RGB')
            clear_image = Image.open(clear_path).convert('RGB')
            
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},  # 雾图
                        {"type": "image"},  # 清晰图
                        {"type": "text", "text": prompt_template}
                    ]
                }
            ]
            
            # 应用聊天模板
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            # 准备输入
            inputs = processor(
                text=[text],
                images=[hazy_image, clear_image],
                return_tensors="pt",
                padding=True
            )
            
            # 移动到 GPU
            inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
            
            # 生成
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
            
            # 解码
            generated_ids = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(inputs['input_ids'], output_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0]
            
            return output_text.strip()
            
        except Exception as e:
            print(f"生成提示词失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            else:
                return f"ERROR: {str(e)}"
    
    return "ERROR: Max retries exceeded"


def process_images(processor, model, pairs, output_dir):
    """批量处理图像对"""
    print("=" * 60)
    print("开始生成提示词...")
    print("=" * 60)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取已处理的图像列表（检查 .txt 文件）
    processed_names = set()
    for txt_file in glob.glob(os.path.join(output_dir, "*.txt")):
        basename = os.path.basename(txt_file)
        name_without_ext = os.path.splitext(basename)[0]
        processed_names.add(name_without_ext)
    if processed_names:
        print(f"已找到 {len(processed_names)} 个已处理的图像")
    
    total = len(pairs)
    success = 0
    failed = 0
    
    for i, pair in enumerate(pairs):
        name = pair['name']
        # 获取不带扩展名的文件名
        name_without_ext = os.path.splitext(name)[0]
        
        # 跳过已处理的
        if name_without_ext in processed_names:
            print(f"[{i+1}/{total}] 跳过已处理: {name}")
            continue
        
        print(f"\n[{i+1}/{total}] 处理: {name}")
        
        # 生成提示词
        prompt = generate_prompt(processor, model, pair['hazy_path'], pair['clear_path'])
        
        # 保存为 txt 文件（文件名与图像名相同，只是扩展名改为 .txt）
        txt_filename = f"{name_without_ext}.txt"
        txt_path = os.path.join(output_dir, txt_filename)
        
        try:
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(prompt)
            
            if prompt.startswith("ERROR"):
                failed += 1
                print(f"  失败: {prompt}")
            else:
                success += 1
                print(f"  成功: {prompt[:100]}...")
        except Exception as e:
            failed += 1
            print(f"  保存失败: {e}")
        
        # 避免请求过于频繁
        time.sleep(1)
    
    print("\n" + "=" * 60)
    print(f"处理完成!")
    print(f"成功: {success}")
    print(f"失败: {failed}")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='使用 Qwen3-VL-8B-Instruct 模型生成图像提示词')
    parser.add_argument('--hazy_dir', type=str, default=HAZY_IMAGE_DIR, 
                        help='雾图目录')
    parser.add_argument('--clear_dir', type=str, default=CLEAR_IMAGE_DIR,
                        help='清晰图目录')
    parser.add_argument('--output', type=str, default=OUTPUT_DIR,
                        help='输出目录')
    parser.add_argument('--skip_download', action='store_true',
                        help='跳过模型下载（如果模型已存在）')
    args = parser.parse_args()
    
    print("=" * 60)
    print("图像提示词生成工具")
    print("=" * 60)
    print(f"雾图目录: {args.hazy_dir}")
    print(f"清晰图目录: {args.clear_dir}")
    print(f"输出目录: {args.output}")
    print("=" * 60)
    
    # 下载模型
    if not args.skip_download:
        model_dir = download_model()
    else:
        model_dir = os.path.join(MODEL_CACHE_DIR, VISION_MODEL_NAME.replace("/", "--"))
        if not os.path.exists(model_dir):
            print("模型不存在，请先运行不带 --skip_download 的命令下载模型")
            return
    
    # 加载模型
    processor, model = load_model(model_dir)
    
    # 获取图像配对
    pairs = get_image_pairs(args.hazy_dir, args.clear_dir)
    
    if not pairs:
        print("错误：未找到匹配的图像对")
        return
    
    # 处理图像
    process_images(processor, model, pairs, args.output)


if __name__ == "__main__":
    main()

