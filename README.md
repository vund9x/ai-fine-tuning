# Unsloth Fine-tuning Pipeline

Pipeline hoàn chỉnh để fine-tune Qwen model sử dụng Unsloth - nhanh hơn 2-5x so với phương pháp truyền thống.

## 🚀 Cài đặt

### Cách 1: Sử dụng script tự động
```bash
python install_unsloth.py
```

### Cách 2: Cài đặt thủ công
```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps xformers trl peft accelerate bitsandbytes
pip install datasets transformers torch
```

### Update các package
```bash
pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
```

## 📁 Cấu trúc thư mục

```
├── fine_tuning/            # Package chính
│   ├── __init__.py
│   ├── config.py           # Cấu hình Unsloth
│   ├── model_utils.py      # Xử lý model với Unsloth
│   ├── data_utils.py       # Xử lý dữ liệu
│   ├── training_utils.py   # Training với SFTTrainer
│   └── merge_utils.py      # Merge với Unsloth
├── dataset/                # Thư mục chứa dữ liệu
├── run_unsloth_pipeline.py # Script chính
├── check_unsloth_config.py # Kiểm tra cấu hình
├── install_unsloth.py      # Cài đặt dependencies
└── check_data_quality.py   # Kiểm tra chất lượng dữ liệu
```

## 📊 Chuẩn bị dữ liệu

Tạo file JSON trong thư mục `dataset/` với các format:

### Format 1: Instruction-Response
```json
[
  {
    "instruction": "Giải thích về AI",
    "output": "Trí tuệ nhân tạo là..."
  }
]
```

### Format 2: Question-Answer
```json
[
  {
    "question": "Python là gì?",
    "answer": "Python là ngôn ngữ lập trình..."
  }
]
```

## 🎯 Sử dụng

### 1. Kiểm tra cấu hình
```bash
python check_unsloth_config.py
```

### 2. Chạy full pipeline (Log INFO)
```bash
python run_unsloth_pipeline.py --action full
```
#### Bật DEBUG (xem traceback đầy đủ)
```bash
FT_LOG_LEVEL=DEBUG python run_unsloth_pipeline.py --action full   # Linux/Mac
$env:FT_LOG_LEVEL="DEBUG"; python run_unsloth_pipeline.py --action full   # PowerShell
```
 
#### Tắt log thấp hơn WARNING khi production
```bash
$env:FT_LOG_LEVEL="WARNING"
```

### 3. Chạy từng bước riêng lẻ

```bash
# Chỉ training
python run_unsloth_pipeline.py --action train

# Chỉ merge
python run_unsloth_pipeline.py --action merge

# Chỉ training và merge
python run_unsloth_pipeline.py --action train_merge

# Chỉ test
python run_unsloth_pipeline.py --action test

# Test tương tác
python run_unsloth_pipeline.py --action interactive

# Xem cấu hình
python run_unsloth_pipeline.py --action config
```

## ⚙️ Cấu hình

### Các tính năng chính:
- **Unsloth Optimization**: Tăng tốc 2-5x
- **4-bit Quantization**: Tiết kiệm 75% memory
- **Optimized LoRA**: r=16 cho hiệu quả tốt nhất
- **Smart Merging**: Hỗ trợ nhiều format output
- **GGUF Export**: Tương thích với llama.cpp

### Memory Usage:
- **7B model**: ~6GB VRAM (4-bit)
- **13B model**: ~10GB VRAM (4-bit)
- **Training**: +2-4GB VRAM

## 🔧 Tùy chỉnh cấu hình

Chỉnh sửa `fine_tuning/config.py`:

```python
# Model settings
MODEL_NAME = "unsloth/Qwen3-4B-unsloth-bnb-4bit"  # Hoặc model khác
MAX_LENGTH = 2048

# LoRA settings
LORA_R = 16  # Tăng lên 32/64 cho chất lượng cao hơn
LORA_ALPHA = 16

# Training
BATCH_SIZE = 2  # Tăng nếu có đủ VRAM
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1
```

## 🚀 Tính năng nổi bật

### 1. Tốc độ cao
- Unsloth tối ưu hóa kernel CUDA
- Gradient checkpointing thông minh
- Memory mapping hiệu quả

### 2. Tiết kiệm memory
- 4-bit quantization
- Optimized attention computation
- Smart batch processing

### 3. Dễ sử dụng
- One-command pipeline
- Automatic model selection
- Built-in testing tools

### 4. Flexible output
- Standard PyTorch format
- GGUF for llama.cpp
- LoRA adapters only

## 🔍 Troubleshooting

### Memory Issues
```bash
# Giảm batch size
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8

# Giảm max length
MAX_LENGTH = 1024
```

### Training Issues
```bash
# Giảm learning rate
LEARNING_RATE = 1e-4

# Giảm LoRA rank
LORA_R = 8
```

### Model Loading Issues
```bash
# Kiểm tra kết nối internet
# Thử model khác: "unsloth/qwen2-1.5b-bnb-4bit"
```

## 🐛 Common Issues & Solutions

### Issue 1: CUDA Out of Memory
```bash
# Solution 1: Giảm batch size
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8

# Solution 2: Giảm max length
MAX_LENGTH = 1024

# Solution 3: Sử dụng gradient checkpointing
GRADIENT_CHECKPOINTING = True
```

### Issue 2: Model Loading Slow
```bash
# Solution: Sử dụng local cache
export HF_HOME="/path/to/cache"
export TRANSFORMERS_CACHE="/path/to/cache"
```

### Issue 3: Training Loss Not Decreasing
```bash
# Solution 1: Tăng learning rate
LEARNING_RATE = 5e-4

# Solution 2: Tăng LoRA rank
LORA_R = 32
LORA_ALPHA = 32

# Solution 3: Kiểm tra dữ liệu
python check_data_quality.py
```

### Issue 4: Poor Generation Quality
```bash
# Solution 1: Tăng training epochs
NUM_EPOCHS = 3

# Solution 2: Cải thiện dữ liệu
# - Thêm nhiều examples đa dạng
# - Đảm bảo format nhất quán
# - Loại bỏ dữ liệu nhiễu

# Solution 3: Fine-tune generation parameters
temperature=0.7
top_p=0.9
repetition_penalty=1.1
```

## 🎯 Advanced Usage

### 1. Custom Model Loading
```python
# Trong config.py, thay đổi model
MODEL_NAME = "unsloth/llama-2-7b-bnb-4bit"  # Llama
MODEL_NAME = "unsloth/mistral-7b-bnb-4bit"  # Mistral
MODEL_NAME = "unsloth/Qwen3-4B-unsloth-bnb-4bit"    # Qwen (default)
```

### 2. Multi-GPU Training
```python
# Trong config.py
BATCH_SIZE = 4  # Tăng batch size
GRADIENT_ACCUMULATION_STEPS = 2  # Giảm accumulation
```

### 3. Custom LoRA Configuration
```python
# Fine-tuning cho chất lượng cao
LORA_R = 64
LORA_ALPHA = 64
LORA_DROPOUT = 0.1

# Fine-tuning nhanh
LORA_R = 8
LORA_ALPHA = 8
LORA_DROPOUT = 0
```

### 4. Export Options
```python
# Trong merge_utils.py, có thể chọn:
save_method="merged_16bit"    # Chất lượng cao
save_method="merged_4bit"     # Tiết kiệm dung lượng
save_method="lora"            # Chỉ LoRA adapters
```

## 📚 Resources

### Official Documentation
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [Unsloth Documentation](https://docs.unsloth.ai/)

### Model Hub
- [Unsloth Models](https://huggingface.co/unsloth)
- [Qwen Models](https://huggingface.co/Qwen)

### Community
- [Unsloth Discord](https://discord.gg/unsloth)
- [Discussions](https://github.com/unslothai/unsloth/discussions)

## 📄 License

This project is licensed under the [Apache 2.0 License](LICENSE)..
