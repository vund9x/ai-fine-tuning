"""
Model utilities sử dụng Unsloth
"""
from __future__ import annotations

import traceback
from typing import Any, Tuple

from unsloth import FastLanguageModel

from .config import Config
from .logging_utils import get_logger

logger = get_logger("model")


def load_model_and_tokenizer() -> Tuple[Any, Any]:
    """Load model và tokenizer sử dụng Unsloth."""
    logger.info("🚀 Đang load model với Unsloth: %s", Config.MODEL_NAME)
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=Config.MODEL_NAME,
            max_seq_length=Config.MAX_LENGTH,
            dtype=Config.get_torch_dtype(),
            load_in_4bit=Config.LOAD_IN_4BIT,
            load_in_8bit=Config.LOAD_IN_8BIT,
            full_finetuning=Config.FULL_FINETUNING,
        )
        logger.info("✅ Đã load model: %s", Config.MODEL_NAME)
        return model, tokenizer
    except Exception as e:
        logger.error("❌ Lỗi khi load model %s: %s", Config.MODEL_NAME, e)
        logger.debug(traceback.format_exc())
        raise


def setup_lora_model(model: Any) -> Any:
    """Thiết lập LoRA với Unsloth.

    Idempotent: nếu model đã được wrap PEFT (PeftModel) thì trả về luôn,
    tránh wrap LoRA chồng lên LoRA khi hàm bị gọi nhiều lần trong cùng tiến trình.
    """
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            logger.info("ℹ️ Model đã có LoRA adapter – bỏ qua setup_lora_model.")
            return model
    except ImportError:
        pass

    if getattr(model, "peft_config", None):
        logger.info("ℹ️ Model đã có peft_config – bỏ qua setup_lora_model.")
        return model

    lora_alpha = Config.LORA_ALPHA if Config.LORA_ALPHA is not None else Config.LORA_R * 2
    logger.info("🔧 Thiết lập LoRA (r=%d, alpha=%d)...", Config.LORA_R, lora_alpha)

    model = FastLanguageModel.get_peft_model(
        model,
        r=Config.LORA_R,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_alpha,
        lora_dropout=Config.LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    logger.info("✅ LoRA setup hoàn thành")
    return model


def prepare_model_for_training(model: Any) -> Any:
    """Chuẩn bị model cho training."""
    FastLanguageModel.for_training(model)
    return model


def prepare_model_for_inference(model: Any) -> Any:
    """Chuẩn bị model cho inference."""
    FastLanguageModel.for_inference(model)
    return model
