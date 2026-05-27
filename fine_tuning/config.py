"""
Cấu hình Unsloth Fine-tuning Pipeline cho Qwen3-4B
"""
import platform
from pathlib import Path
import torch

_PACKAGE_DIR = Path(__file__).resolve().parent

def load_prompt(file_path: "str | Path") -> str:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        raise Exception(f"Prompt file not found: {Path(file_path).name}")

class Config:
    # ==================== CORE MODEL SETTINGS ====================
    MODEL_NAME = "Qwen/Qwen3-4B" # unsloth/Qwen3-4B-unsloth-bnb-4bit
    MAX_LENGTH = 2048 # Độ dài sequence tối đa
    SYSTEM_INSTRUCTION = load_prompt(_PACKAGE_DIR / "system_instruction.txt")
    DEFAULT_INSTRUCTION = "Bạn hãy trả lời câu hỏi sau:"
    
    # ==================== DATA CONFIGURATION ====================
    DATASET_FOLDER = "dataset/v3"
    EVAL_SPLIT_RATIO = 0.1 # Tỷ lệ validation
    # Windows multi-worker DataLoader hay lỗi spawn -> default 0 trên Windows.
    DATALOADER_NUM_WORKERS = 0 if platform.system() == "Windows" else 8
    PACKING = True # Đóng gói nhiều mẫu ngắn
    
    # ==================== TRAINING PARAMS ====================
    ## Basic
    NUM_EPOCHS = 4 # Số epoch huấn luyện
    BATCH_SIZE = 32 # Kích thước batch
    GRADIENT_ACCUMULATION_STEPS = 1 # Số bước tích lũy gradient
    LEARNING_RATE = 1.35e-5 # Tỷ lệ học
    WARMUP_RATIO = 0.04 # Tỷ lệ warmup
    
    ## Optimization
    OPTIM = "adamw_bnb_8bit" # Options: "adamw", "adamw_8bit", "adamw_bnb_4bit", "adamw_bnb_8bit"
    WEIGHT_DECAY = 0.1 # Hệ số weight decay
    MAX_GRAD_NORM = 0.9 # Chuẩn hóa gradient
    LR_SCHEDULER_TYPE = "cosine" # Loại scheduler: "linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"
    
    ## Memory Management
    FP16 = not torch.cuda.is_bf16_supported()
    BF16 = torch.cuda.is_bf16_supported()
    GRADIENT_CHECKPOINTING = True # Sử dụng gradient checkpointing để tiết kiệm bộ nhớ
    
    # ==================== LORA CONFIG ====================
    LORA_R = 32 # Kích thước rank của LORA
    # Để None để tự động = 2 * LORA_R tại runtime (tránh stale khi user đổi LORA_R sau import).
    LORA_ALPHA = None
    LORA_DROPOUT = 0.05 # Tỷ lệ dropout của LORA
    FULL_FINETUNING = False # True nếu muốn fine-tune toàn bộ mô hình, False nếu chỉ fine-tune LORA
    
    # ==================== QUANTIZATION ====================
    LOAD_IN_4BIT = True # True nếu muốn tải mô hình ở định dạng 4-bit (training)
    LOAD_IN_8BIT = False # True nếu muốn tải mô hình ở định dạng 8-bit
    # Khi merge LoRA -> 16bit, KHÔNG nên load base ở 4-bit (chất lượng kém do dequant).
    # Đặt True chỉ khi VRAM hạn chế và chấp nhận trade-off.
    MERGE_LOAD_IN_4BIT = False
    SAVE_METHOD = "merged_16bit"  # merged_16bit/merged_4bit/gguf
    QUANTIZATION_METHOD = "q8_0"  # For GGUF q8_0, q5_k_m, q4_k_m,...
    
    # ==================== VALIDATION & LOGGING ====================
    LOGGING_STEPS = 10 # Số bước để ghi log
    EVAL_STRATEGY = "steps" # Chiến lược đánh giá: "no", "epoch", "steps"
    EVAL_STEPS = 100 # Số bước để đánh giá
    SAVE_STEPS = 100 # Số bước để lưu mô hình
    EVAL_BATCH_SIZE = 32 # Kích thước batch cho đánh giá
    LOAD_BEST_MODEL_AT_END = True # Tải mô hình tốt nhất khi kết thúc huấn luyện
    REPORT_TO = "none" # Nơi báo cáo kết quả: "tensorboard", "wandb", "none"
    
    # ==================== INFERENCE SETTINGS ====================
    GENERATE_MAX_NEW_TOKENS = 1024 # Số token tối đa sinh ra
    GENERATE_TEMPERATURE = 0.7 # Nhiệt độ sinh (0.0-1.0)
    GENERATE_DO_SAMPLE = True # Sử dụng sampling thay vì greedy decoding
    GENERATE_TOP_P = 0.8 # Top-p sampling (0.0-1.0)
    GENERATE_TOP_K = 20 # Top-k sampling (0-1000)
    GENERATE_REPETITION_PENALTY = 1.2 # Hình phạt lặp lại (1.0-2.0)
    
    # ==================== OUTPUT CONFIG ====================
    VERSION = "v5"
    OUTPUT_DIR = f"{VERSION}/qwen-finetuned"
    MERGED_OUTPUT_DIR = f"{VERSION}/qwen-merged"
    OUTPUT_DIR_SUFFIX = ""
    
    @staticmethod
    def get_torch_dtype() -> "torch.dtype":
        """Xác định dtype tự động dựa trên phần cứng"""
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16