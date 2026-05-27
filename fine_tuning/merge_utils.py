"""
Merge utilities sử dụng Unsloth
"""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple

from unsloth import FastLanguageModel

from .config import Config
from .logging_utils import get_logger, safe_path

logger = get_logger("merge")


def _load_from_checkpoint() -> Tuple[Any, Any]:
    """Load model + LoRA adapter từ Config.OUTPUT_DIR (dùng khi không có model trong RAM)."""
    logger.info("🔄 Đang load model + LoRA từ checkpoint: %s", safe_path(Config.OUTPUT_DIR))
    return FastLanguageModel.from_pretrained(
        model_name=Config.OUTPUT_DIR,
        max_seq_length=Config.MAX_LENGTH,
        dtype=Config.get_torch_dtype(),
        load_in_4bit=Config.MERGE_LOAD_IN_4BIT,
    )


def merge_and_save_model(model: Optional[Any] = None, tokenizer: Optional[Any] = None) -> None:
    """Merge LoRA weights và save model.

    Nếu được truyền model+tokenizer (đã train trong RAM), sẽ dùng trực tiếp.
    Nếu không, fallback load lại từ Config.OUTPUT_DIR.
    """
    logger.info("🔄 Đang merge và save model...")

    if model is None or tokenizer is None:
        model, tokenizer = _load_from_checkpoint()
    else:
        logger.info("♻️ Reuse model + tokenizer trong RAM, bỏ qua reload từ disk.")

    FastLanguageModel.for_inference(model)

    logger.info("💾 Đang save merged model vào %s ...", safe_path(Config.MERGED_OUTPUT_DIR))
    os.makedirs(Config.MERGED_OUTPUT_DIR, exist_ok=True)

    try:
        model.save_pretrained_merged(
            Config.MERGED_OUTPUT_DIR,
            tokenizer,
            save_method=Config.SAVE_METHOD,
        )
        logger.info("✅ Đã save merged model (%s).", Config.SAVE_METHOD)
    except Exception as e:
        logger.error("❌ Lỗi khi save merged model: %s", e)
        raise

    try:
        logger.info("💾 Đang save thêm định dạng GGUF...")
        model.save_pretrained_gguf(
            Config.MERGED_OUTPUT_DIR,
            tokenizer,
            quantization_method=Config.QUANTIZATION_METHOD,
        )
        logger.info("✅ Save GGUF hoàn thành!")
    except Exception as e:
        logger.warning("⚠️ Bỏ qua bước save GGUF do lỗi: %s", e)


def save_lora_adapters(model: Optional[Any] = None, tokenizer: Optional[Any] = None) -> None:
    """Save riêng LoRA adapters. Reuse model+tokenizer trong RAM nếu được truyền vào."""
    logger.info("💾 Đang save LoRA adapters...")

    if model is None or tokenizer is None:
        model, tokenizer = _load_from_checkpoint()
    else:
        logger.info("♻️ Reuse model + tokenizer trong RAM, bỏ qua reload từ disk.")

    lora_dir = f"{Config.OUTPUT_DIR}_lora_only"
    os.makedirs(lora_dir, exist_ok=True)
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    logger.info("✅ LoRA adapters đã được save vào %s", safe_path(lora_dir))
