"""
Script kiểm tra cấu hình Unsloth
"""
from __future__ import annotations

import glob
import json
import os

import torch
from unsloth import FastLanguageModel

from fine_tuning.config import Config
from fine_tuning.data_utils import load_json_data
from fine_tuning.logging_utils import get_logger, log_section, safe_path

logger = get_logger("check_config")

CRITICAL_DEPS = ["unsloth", "transformers", "trl", "peft"]


def check_environment(strict: bool = False) -> bool:
    log_section(logger, "🔍 KIỂM TRA MÔI TRƯỜNG")

    for dep in CRITICAL_DEPS:
        try:
            module = __import__(dep)
            logger.info("✅ %s: %s", dep.capitalize(), getattr(module, "__version__", "?"))
        except ImportError:
            logger.error("❌ %s chưa được cài đặt. Chạy 'pip install %s'", dep.capitalize(), dep)
            if strict:
                return False
        except Exception as e:
            logger.error("❌ Lỗi khi kiểm tra %s: %s", dep.capitalize(), e)
            if strict:
                return False

    logger.info("🔥 CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("🔥 CUDA version: %s", torch.version.cuda)
        logger.info("🔥 GPU count: %d", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            logger.info("🔥 GPU %d: %s (%.1f GB)", i, props.name, props.total_memory / 1024**3)
    logger.info("🧠 BF16 supported: %s", torch.cuda.is_bf16_supported())
    return True


def check_dataset() -> bool:
    log_section(logger, "📊 KIỂM TRA DATASET")

    if not os.path.exists(Config.DATASET_FOLDER):
        logger.error("❌ Không tìm thấy thư mục dataset: %s", safe_path(Config.DATASET_FOLDER))
        return False

    json_files = glob.glob(os.path.join(Config.DATASET_FOLDER, "*.json"))
    if not json_files:
        logger.error("❌ Không tìm thấy file JSON nào trong: %s", safe_path(Config.DATASET_FOLDER))
        return False

    logger.info("✅ Tìm thấy %d file JSON", len(json_files))
    total_samples = 0
    for file_path in json_files:
        name = os.path.basename(file_path)
        try:
            data = load_json_data(file_path)
            logger.info("   📄 %s: %d samples", name, len(data))
            total_samples += len(data)
        except json.JSONDecodeError as e:
            logger.error("   ❌ %s: Lỗi đọc JSON - %s", name, e)
        except FileNotFoundError:
            logger.error("   ❌ %s: File không tồn tại", name)
        except Exception as e:
            logger.error("   ❌ %s: Lỗi không xác định - %s", name, e)

    logger.info("📊 Tổng cộng: %d samples", total_samples)
    return total_samples > 0


def check_model_access() -> bool:
    log_section(logger, "🤖 KIỂM TRA MODEL ACCESS")

    try:
        logger.info("🔄 Đang thử load model: %s", Config.MODEL_NAME)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=Config.MODEL_NAME,
            max_seq_length=512,
            dtype=None,
            load_in_4bit=True,
        )
        logger.info("✅ Model load thành công!")
        logger.info("📏 Model max length: %s", tokenizer.model_max_length)
        logger.info("🔤 Vocab size: %s", tokenizer.vocab_size)

        tokens = tokenizer("Hello, this is a test.", return_tensors="pt")
        logger.info("🧪 Test tokenization: %d tokens", len(tokens['input_ids'][0]))

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True
    except ImportError:
        logger.error("❌ Thư viện Unsloth/Transformers chưa cài đặt.")
        return False
    except Exception as e:
        logger.error("❌ Lỗi khi load model: %s. Kiểm tra tên model & kết nối internet.", e)
        return False


def check_directories() -> bool:
    log_section(logger, "📁 KIỂM TRA THƯ MỤC")

    for dir_path in [Config.DATASET_FOLDER, Config.OUTPUT_DIR, Config.MERGED_OUTPUT_DIR]:
        if os.path.exists(dir_path):
            logger.info("✅ %s: Đã tồn tại", safe_path(dir_path))
        else:
            try:
                os.makedirs(dir_path, exist_ok=True)
                logger.info("✅ %s: Đã tạo mới", safe_path(dir_path))
            except Exception as e:
                logger.error("❌ %s: Không thể tạo - %s", safe_path(dir_path), e)
                return False
    return True


def main() -> None:
    log_section(logger, "🔍 KIỂM TRA CẤU HÌNH UNSLOTH PIPELINE", width=60)

    if not check_environment():
        logger.error("❌ Môi trường chưa sẵn sàng!")
        return
    if not check_directories():
        logger.error("❌ Có lỗi với thư mục!")
        return
    if not check_dataset():
        logger.error("❌ Dataset chưa sẵn sàng!")
        return
    if not check_model_access():
        logger.error("❌ Không thể truy cập model!")
        return

    log_section(logger, "⚙️ CẤU HÌNH HIỆN TẠI")
    effective_alpha = Config.LORA_ALPHA if Config.LORA_ALPHA is not None else Config.LORA_R * 2
    for k, v in [
        ("🤖 Model", Config.MODEL_NAME),
        ("📏 Max length", Config.MAX_LENGTH),
        ("🎯 LoRA r", Config.LORA_R),
        ("🎯 LoRA alpha", effective_alpha),
        ("📊 Batch size", Config.BATCH_SIZE),
        ("📊 Gradient accumulation", Config.GRADIENT_ACCUMULATION_STEPS),
        ("📈 Learning rate", Config.LEARNING_RATE),
        ("🔄 Epochs", Config.NUM_EPOCHS),
        ("💾 Output dir", safe_path(Config.OUTPUT_DIR)),
        ("💾 Merged dir", safe_path(Config.MERGED_OUTPUT_DIR)),
    ]:
        logger.info("%s: %s", k, v)

    logger.info("✅ TẤT CẢ KIỂM TRA HOÀN THÀNH!")
    logger.info("🚀 Chạy pipeline bằng: python run_unsloth_pipeline.py")


if __name__ == "__main__":
    main()
