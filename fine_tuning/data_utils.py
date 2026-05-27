"""
Data utilities với format tối ưu cho Unsloth (dùng chat template của tokenizer)
"""
from __future__ import annotations

import glob
import json
import os
import traceback
from typing import Any, Dict, List, Optional

from datasets import Dataset

from .config import Config
from .logging_utils import get_logger, safe_path

logger = get_logger("data")


def _extract_fields(item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Trích xuất (system, user, assistant) từ 1 item theo các format hỗ trợ.
    Trả về None nếu không hợp lệ."""
    instruction = ""
    input_text = ""
    output_text = ""

    if 'instruction' in item and 'output' in item:
        instruction = item.get('instruction') or ""
        output_text = item.get('output') or ""
        if 'input' in item and isinstance(item['input'], str) and item['input'].strip():
            input_text = item['input']
    elif 'question' in item and 'answer' in item:
        instruction = item.get('question') or ""
        output_text = item.get('answer') or ""
    elif 'input' in item and 'output' in item:
        instruction = Config.DEFAULT_INSTRUCTION
        input_text = item.get('input') or ""
        output_text = item.get('output') or ""
    else:
        return None

    if not isinstance(instruction, str) or not isinstance(output_text, str):
        return None
    if not instruction.strip() or not output_text.strip():
        return None

    user_content = instruction.strip()
    if input_text and isinstance(input_text, str) and input_text.strip():
        user_content = f"{user_content}\n\n{input_text.strip()}"

    return {
        "system": Config.SYSTEM_INSTRUCTION,
        "user": user_content,
        "assistant": output_text.strip(),
    }


def process_data_item(item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Backward-compatible: trả về dict raw fields hoặc None."""
    return _extract_fields(item)


def load_json_data(file_path: str) -> List[Dict[str, str]]:
    """Đọc 1 file JSON, trả về list các raw item {system, user, assistant}.
    Log số sample bị skip (định dạng không hợp lệ / rỗng)."""
    name = os.path.basename(file_path)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        processed: List[Dict[str, str]] = []
        skipped = 0
        if isinstance(data, list):
            for item in data:
                ex = _extract_fields(item)
                if ex:
                    processed.append(ex)
                else:
                    skipped += 1
        else:
            logger.warning("%s: root JSON không phải list, bỏ qua.", name)
        if skipped:
            logger.warning("%s: skipped %d sample không hợp lệ/rỗng.", name, skipped)
        return processed
    except Exception as e:
        logger.error("Lỗi khi đọc file %s: %s", name, e)
        logger.debug(traceback.format_exc())
        return []


def load_all_data() -> List[Dict[str, str]]:
    """Load toàn bộ dataset từ thư mục cấu hình. Trả về list raw item."""
    if not os.path.exists(Config.DATASET_FOLDER):
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {safe_path(Config.DATASET_FOLDER)}")

    json_files = glob.glob(os.path.join(Config.DATASET_FOLDER, "*.json"))
    if not json_files:
        raise FileNotFoundError(f"Không tìm thấy file JSON nào trong: {safe_path(Config.DATASET_FOLDER)}")

    all_data: List[Dict[str, str]] = []
    logger.info("📁 Tìm thấy %d file JSON trong %s", len(json_files), safe_path(Config.DATASET_FOLDER))
    for file_path in json_files:
        data = load_json_data(file_path)
        all_data.extend(data)
        logger.info("   - %s: loaded %d samples", os.path.basename(file_path), len(data))

    logger.info("📊 Tổng cộng: %d samples", len(all_data))
    return all_data


def format_with_chat_template(example: Dict[str, str], tokenizer: Any) -> Dict[str, str]:
    """Apply chat template của tokenizer cho 1 example raw."""
    messages = [
        {"role": "system", "content": example["system"]},
        {"role": "user", "content": example["user"]},
        {"role": "assistant", "content": example["assistant"]},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    return {"text": text}


def prepare_dataset(tokenizer: Any) -> Dataset:
    """Chuẩn bị dataset cho Unsloth – format theo chat template của model."""
    logger.info("📊 Đang chuẩn bị dataset...")

    raw_data = load_all_data()
    if not raw_data:
        raise ValueError("Không có dữ liệu để training!")

    dataset = Dataset.from_list(raw_data)
    dataset = dataset.map(
        lambda ex: format_with_chat_template(ex, tokenizer),
        remove_columns=dataset.column_names,
        desc="Applying chat template",
    )

    logger.info("✅ Dataset đã sẵn sàng với %d samples", len(dataset))
    return dataset
