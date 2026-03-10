# 图像提示词生成工具

使用 Qwen3-VL-8B-Instruct 模型生成从雾图到清晰图的图像生成指导提示词。

## 模型下载

模型从 [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct) 下载，保存到 `/data/wyn/huggingface_cache/AI-ModelScope/` 目录。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 首次运行（自动下载模型）

```bash
python generate_prompts.py
```

这将：
1. 从 ModelScope 下载 Qwen3-VL-8B-Instruct 模型
2. 扫描 `/data/wyn/new_learning/RESIDE-hazy/` 目录下的雾图
3. 扫描 `/data/wyn/new_learning/RESIDE-clear-sr/result/` 目录下的清晰图
4. 匹配图像对并生成提示词
5. 输出到 `outputs/prompts.jsonl`

### 2. 跳过模型下载（如果模型已存在）

```bash
python generate_prompts.py --skip_download
```

### 3. 自定义目录

```bash
python generate_prompts.py \
    --hazy_dir /path/to/hazy/images \
    --clear_dir /path/to/clear/images \
    --output /path/to/output.jsonl
```

## 输出格式

输出为 JSONL 格式，每行包含：

```json
{
    "name": "0025.png",
    "hazy_path": "/data/wyn/new_learning/RESIDE-hazy/0025.png",
    "clear_path": "/data/wyn/newIDE-clear-sr_learning/RES/result/0025.png",
    "prompt": "Remove all fog and haze from the image. Enhance visibility by dramatically increasing contrast, sharpness, and color saturation..."
}
```

## 配置说明

可以在脚本中修改以下配置：

- `MODEL_CACHE_DIR`: 模型缓存目录（默认：`/data/wyn/huggingface_cache/AI-ModelScope`）
- `VISION_MODEL_NAME`: 视觉模型名称（默认：`Qwen/Qwen3-VL-8B-Instruct`）
- `HAZY_IMAGE_DIR`: 雾图目录
- `CLEAR_IMAGE_DIR`: 清晰图目录
- `OUTPUT_DIR`: 输出目录

## 注意事项

1. **显存要求**: Qwen3-VL-8B-Instruct 模型需要较大显存（约 16GB），建议使用 GPU 运行
2. **处理速度**: 图像处理速度取决于 GPU 性能，每张图像约需 5-10 秒
3. **断点续传**: 脚本支持断点续传，已处理的图像会自动跳过
4. **输出格式**: 使用 JSONL 格式，方便后续处理和流式读取
