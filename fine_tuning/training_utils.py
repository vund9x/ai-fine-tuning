"""
Training utilities sử dụng Unsloth
"""
from __future__ import annotations

import os
from math import ceil
from typing import Any

import torch
from datasets import Dataset, DatasetDict
from trl import SFTConfig, SFTTrainer
from unsloth import is_bfloat16_supported, unsloth_train

from .config import Config
from .logging_utils import get_logger, safe_path

logger = get_logger("train")


def _validate_eval_save_config() -> None:
    """Validate cấu hình eval/save để tránh HF raise lúc runtime."""
    if not Config.LOAD_BEST_MODEL_AT_END:
        return
    if Config.EVAL_STRATEGY == "no":
        raise ValueError(
            "LOAD_BEST_MODEL_AT_END=True nhưng EVAL_STRATEGY='no'. "
            "Set EVAL_STRATEGY thành 'steps' hoặc 'epoch'."
        )
    if Config.EVAL_STRATEGY == "steps" and Config.EVAL_STEPS != Config.SAVE_STEPS:
        raise ValueError(
            f"LOAD_BEST_MODEL_AT_END=True yêu cầu EVAL_STEPS == SAVE_STEPS, "
            f"hiện tại EVAL_STEPS={Config.EVAL_STEPS}, SAVE_STEPS={Config.SAVE_STEPS}."
        )


def create_trainer(model: Any, tokenizer: Any, dataset: Dataset) -> SFTTrainer:
    """Tạo SFTTrainer với Unsloth"""
    logger.info("🏋️ Đang thiết lập trainer...")
    _validate_eval_save_config()
    # KV-cache không tương thích với gradient checkpointing -> tắt khi train,
    # sẽ bật lại trước evaluate()/inference.
    model.config.use_cache = False
    torch.backends.cudnn.benchmark = True

    if not isinstance(dataset, DatasetDict):
        dataset = dataset.train_test_split(
            test_size=Config.EVAL_SPLIT_RATIO,
            seed=3407,
        )
        logger.info("✅ Đã chia dataset: train=%d, val=%d", len(dataset['train']), len(dataset['test']))

    num_gpus = max(1, torch.cuda.device_count())
    total_steps = ceil(
        len(dataset['train']) * Config.NUM_EPOCHS /
        (Config.BATCH_SIZE * Config.GRADIENT_ACCUMULATION_STEPS * num_gpus)
    )
    warmup_steps = int(total_steps * Config.WARMUP_RATIO)
    logger.info("🔥 Warmup steps: %d (total %d)", warmup_steps, total_steps)

    eval_config = {}
    if 'test' in dataset:
        eval_config = {
            'eval_strategy': Config.EVAL_STRATEGY,
            'save_strategy': Config.EVAL_STRATEGY,
            'eval_steps': None if Config.EVAL_STRATEGY == "epoch" else Config.EVAL_STEPS,
            'save_steps': None if Config.EVAL_STRATEGY == "epoch" else Config.SAVE_STEPS,
            'per_device_eval_batch_size': Config.EVAL_BATCH_SIZE,
            'metric_for_best_model': "eval_loss",
            'greater_is_better': False,
            'load_best_model_at_end': Config.LOAD_BEST_MODEL_AT_END,
            'save_total_limit': 2,
            'dataloader_pin_memory': True,
        }

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset['train'],
        eval_dataset=dataset['test'] if 'test' in dataset else None,
        dataset_text_field="text",
        max_seq_length=Config.MAX_LENGTH,
        dataset_num_proc=Config.DATALOADER_NUM_WORKERS,
        packing=Config.PACKING,
        args=SFTConfig(
            per_device_train_batch_size=Config.BATCH_SIZE,
            gradient_accumulation_steps=Config.GRADIENT_ACCUMULATION_STEPS,
            warmup_steps=warmup_steps,
            num_train_epochs=Config.NUM_EPOCHS,
            learning_rate=Config.LEARNING_RATE,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=Config.LOGGING_STEPS,
            optim=Config.OPTIM,
            weight_decay=Config.WEIGHT_DECAY,
            lr_scheduler_type=Config.LR_SCHEDULER_TYPE,
            seed=3407,
            output_dir=Config.OUTPUT_DIR,
            dataloader_num_workers=Config.DATALOADER_NUM_WORKERS,
            gradient_checkpointing=Config.GRADIENT_CHECKPOINTING,
            max_grad_norm=Config.MAX_GRAD_NORM,
            report_to=Config.REPORT_TO,
            **eval_config,
        ),
    )

    logger.info("✅ Trainer đã sẵn sàng")
    return trainer


def train_model(trainer: SFTTrainer) -> Any:
    """Thực hiện training."""
    logger.info("🚀 Bắt đầu training...")

    gpu_stats = trainer.model.get_memory_footprint()
    logger.info("💻 GPU memory footprint: %.2f GB", gpu_stats / 1024**3)

    trainer_stats = unsloth_train(trainer)

    logger.info("✅ Training hoàn thành!")
    logger.info("- Training time: %.2f seconds", trainer_stats.metrics['train_runtime'])
    logger.info("- Samples per second: %.2f", trainer_stats.metrics['train_samples_per_second'])

    if trainer.eval_dataset:
        trainer.model.config.use_cache = True
        eval_results = trainer.evaluate()
        trainer.model.config.use_cache = False
        eval_loss = eval_results['eval_loss']
        ppl = torch.exp(torch.tensor(eval_loss)).item()
        logger.info("📊 Validation loss: %.5f | perplexity: %.3f", eval_loss, ppl)

        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        results_path = os.path.join(Config.OUTPUT_DIR, "validation_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(f"- Validation Loss: {eval_loss:.5f}\n")
            f.write(f"- Perplexity: {ppl:.5f}\n")
        logger.info("💾 Validation results saved to %s", safe_path(results_path))

    return trainer_stats
