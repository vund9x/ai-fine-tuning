"""
Main script chạy full pipeline với Unsloth
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from typing import Any, Optional, Tuple

import torch
from transformers import TextStreamer
from unsloth import FastLanguageModel

from fine_tuning.config import Config
from fine_tuning.data_utils import prepare_dataset
from fine_tuning.logging_utils import get_logger, log_section, safe_path
from fine_tuning.merge_utils import merge_and_save_model, save_lora_adapters
from fine_tuning.model_utils import (
    load_model_and_tokenizer,
    prepare_model_for_inference,
    prepare_model_for_training,
    setup_lora_model,
)
from fine_tuning.training_utils import create_trainer, train_model

logger = get_logger("pipeline")


class PipelineManager:
    def __init__(self) -> None:
        """Khởi tạo state cho 1 lần chạy pipeline."""
        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self.trainer: Optional[Any] = None
        self.dataset: Optional[Any] = None
        self.merged_model: Optional[Any] = None
        self.merged_tokenizer: Optional[Any] = None

    def clear_memory(self) -> None:
        """Dọn dẹp memory GPU."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            logger.info("🧹 Đã dọn dẹp GPU memory.")

    def _load_model_for_training(self) -> Tuple[Any, Any]:
        if self.model is None or self.tokenizer is None:
            self.model, self.tokenizer = load_model_and_tokenizer()
        self.model = setup_lora_model(self.model)
        self.model = prepare_model_for_training(self.model)
        return self.model, self.tokenizer

    def _load_merged_model_for_inference(self) -> Tuple[Optional[Any], Optional[Any]]:
        if self.merged_model is not None and self.merged_tokenizer is not None:
            logger.info("🔄 Đang sử dụng merged model đã load sẵn.")
            return self.merged_model, self.merged_tokenizer

        merged_output_dir = Config.MERGED_OUTPUT_DIR
        if not os.path.exists(merged_output_dir):
            logger.error("❌ Không tìm thấy merged model tại %s. Vui lòng chạy merge trước.",
                         safe_path(merged_output_dir))
            return None, None

        logger.info("🔄 Đang load merged model từ: %s", safe_path(merged_output_dir))
        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=merged_output_dir,
                max_seq_length=Config.MAX_LENGTH,
                dtype=Config.get_torch_dtype(),
                load_in_4bit=False,
            )
            prepare_model_for_inference(model)
            logger.info("✅ Merged model đã load thành công và sẵn sàng cho inference.")
            self.merged_model = model
            self.merged_tokenizer = tokenizer
            return model, tokenizer
        except Exception as e:
            logger.error("❌ Lỗi khi load merged model từ %s: %s", safe_path(merged_output_dir), e)
            logger.debug(traceback.format_exc())
            return None, None

    def train_pipeline(self) -> bool:
        try:
            log_section(logger, "🚀 BẮT ĐẦU TRAINING PIPELINE")

            model, tokenizer = self._load_model_for_training()
            self.dataset = prepare_dataset(tokenizer)
            self.trainer = create_trainer(model, tokenizer, self.dataset)
            train_model(self.trainer)

            output_dir = Config.OUTPUT_DIR
            logger.info("💾 Đang save model vào %s ...", safe_path(output_dir))
            os.makedirs(output_dir, exist_ok=True)
            self.trainer.save_model(output_dir)
            self.tokenizer.save_pretrained(output_dir)

            logger.info("✅ TRAINING PIPELINE HOÀN THÀNH!")
            return True
        except Exception as e:
            logger.error("❌ Lỗi trong training pipeline: %s", e)
            logger.debug(traceback.format_exc())
            return False
        finally:
            self.clear_memory()

    def merge_pipeline(self) -> bool:
        try:
            log_section(logger, "🔄 BẮT ĐẦU MERGE PIPELINE")

            output_dir = Config.OUTPUT_DIR
            if not os.path.exists(output_dir):
                logger.error("❌ Không tìm thấy model đã train tại %s. Vui lòng chạy training trước.",
                             safe_path(output_dir))
                return False

            merge_and_save_model(model=self.model, tokenizer=self.tokenizer)
            save_lora_adapters(model=self.model, tokenizer=self.tokenizer)

            logger.info("✅ MERGE PIPELINE HOÀN THÀNH!")
            return True
        except Exception as e:
            logger.error("❌ Lỗi trong merge pipeline: %s", e)
            logger.debug(traceback.format_exc())
            return False
        finally:
            self.clear_memory()

    def _generate(self, model: Any, tokenizer: Any, messages: list) -> str:
        """Dùng chung cho test_model & interactive_test. Trả về assistant text."""
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        streamer = TextStreamer(tokenizer, skip_prompt=True)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=Config.GENERATE_MAX_NEW_TOKENS,
                temperature=Config.GENERATE_TEMPERATURE,
                do_sample=Config.GENERATE_DO_SAMPLE,
                top_p=Config.GENERATE_TOP_P,
                top_k=Config.GENERATE_TOP_K,
                repetition_penalty=Config.GENERATE_REPETITION_PENALTY,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer,
            )
        gen_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    def test_model(self) -> bool:
        try:
            log_section(logger, "🧪 BẮT ĐẦU TEST MODEL")
            model, tokenizer = self._load_merged_model_for_inference()
            if model is None or tokenizer is None:
                return False

            test_prompts = [
                "Xin chào, bạn là ai?",
                "Hãy giải thích về trí tuệ nhân tạo.",
                "Python là gì?",
            ]
            for i, prompt in enumerate(test_prompts, 1):
                logger.info("🔸 Test %d: %s", i, prompt)
                print("🤖 AI: ", end="", flush=True)
                self._generate(model, tokenizer, [
                    {"role": "system", "content": Config.SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ])
                print()
            logger.info("✅ TEST MODEL HOÀN THÀNH!")
            return True
        except Exception as e:
            logger.error("❌ Lỗi khi test model: %s. Đảm bảo model đã được merge thành công.", e)
            logger.debug(traceback.format_exc())
            return False
        finally:
            self.clear_memory()

    def interactive_test(self) -> bool:
        try:
            log_section(logger, "💬 CHẾ ĐỘ TEST TƯƠNG TÁC")
            model, tokenizer = self._load_merged_model_for_inference()
            if model is None or tokenizer is None:
                return False

            logger.info("✅ Model đã sẵn sàng!")
            logger.info("💡 Gõ 'quit'/'exit'/'q' để thoát, '/reset' để xoá lịch sử.")

            history = [{"role": "system", "content": Config.SYSTEM_INSTRUCTION}]
            while True:
                user_input = input("\n🤔 Bạn: ").strip()
                if user_input.lower() in ['quit', 'exit', 'q']:
                    logger.info("👋 Tạm biệt!")
                    break
                if user_input == '/reset':
                    history = [{"role": "system", "content": Config.SYSTEM_INSTRUCTION}]
                    logger.info("🧹 Đã xoá lịch sử hội thoại.")
                    continue
                if not user_input:
                    continue
                history.append({"role": "user", "content": user_input})
                print("🤖 AI: ", end="", flush=True)
                assistant_text = self._generate(model, tokenizer, history)
                history.append({"role": "assistant", "content": assistant_text})
                print()
            return True
        except Exception as e:
            logger.error("❌ Lỗi trong interactive test: %s.", e)
            logger.debug(traceback.format_exc())
            return False
        finally:
            self.clear_memory()

    def check_config(self) -> None:
        log_section(logger, "⚙️ KIỂM TRA CẤU HÌNH")

        effective_alpha = Config.LORA_ALPHA if Config.LORA_ALPHA is not None else Config.LORA_R * 2
        info = [
            ("🤖 Model", Config.MODEL_NAME),
            ("📁 Dataset folder", safe_path(Config.DATASET_FOLDER)),
            ("📤 Output dir", safe_path(Config.OUTPUT_DIR)),
            ("📤 Merged output dir", safe_path(Config.MERGED_OUTPUT_DIR)),
            ("📏 Max length", Config.MAX_LENGTH),
            ("🎯 LoRA r", Config.LORA_R),
            ("🎯 LoRA alpha", effective_alpha),
            ("📊 Batch size", Config.BATCH_SIZE),
            ("📊 Gradient accumulation", Config.GRADIENT_ACCUMULATION_STEPS),
            ("📈 Learning rate", Config.LEARNING_RATE),
            ("🔄 Epochs", Config.NUM_EPOCHS),
            ("🔥 GPU available", torch.cuda.is_available()),
        ]
        if torch.cuda.is_available():
            info.append(("🔥 GPU name", torch.cuda.get_device_name()))
            info.append(("🔥 GPU memory (GB)", f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}"))
        info.extend([
            ("🧠 BF16 supported", torch.cuda.is_bf16_supported()),
            ("📦 Packing enabled", Config.PACKING),
            ("📊 Dataloader workers", Config.DATALOADER_NUM_WORKERS),
            ("📝 Report to", Config.REPORT_TO),
            ("💡 Default instruction", Config.DEFAULT_INSTRUCTION),
            ("💾 Output suffix", Config.OUTPUT_DIR_SUFFIX or "None"),
        ])
        for k, v in info:
            logger.info("%s: %s", k, v)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsloth Fine-tuning Pipeline")
    parser.add_argument("--action", choices=[
        "train", "merge", "test", "interactive", "full", "config", "train_merge"
    ], default="full", help="Action to perform")
    parser.add_argument("--output_suffix", type=str, default="",
                        help="Suffix for output and merged output directories to distinguish runs.")

    args = parser.parse_args()

    if args.output_suffix:
        Config.OUTPUT_DIR_SUFFIX = args.output_suffix
        Config.OUTPUT_DIR = f"{Config.VERSION}/qwen-finetuned_{Config.OUTPUT_DIR_SUFFIX}"
        Config.MERGED_OUTPUT_DIR = f"{Config.VERSION}/qwen-merged_{Config.OUTPUT_DIR_SUFFIX}"

    manager = PipelineManager()

    if args.action == "config":
        manager.check_config()
        return

    success = True

    if args.action in ["train", "full", "train_merge"]:
        success = manager.train_pipeline()
        if not success:
            sys.exit(1)

    if args.action in ["merge", "full", "train_merge"] and success:
        success = manager.merge_pipeline()
        if not success:
            sys.exit(1)

    if args.action in ["test", "full"] and success:
        success = manager.test_model()

    if args.action == "interactive":
        manager.interactive_test()


if __name__ == "__main__":
    main()
