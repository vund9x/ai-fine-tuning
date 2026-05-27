import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
import sys
import os
import argparse # Import argparse

_SCRIPT_DIR = Path(__file__).resolve().parent

def load_json_data(file_path):
    """Tải dữ liệu JSON từ một file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json_data(data, file_path):
    """Lưu dữ liệu JSON vào một file, tạo thư mục cha nếu cần."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def clean_instruction(text):
    """Chuẩn hóa văn bản instruction để so sánh."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

def calculate_similarity(str1, str2):
    """Tính toán độ tương đồng giữa hai chuỗi instruction."""
    return SequenceMatcher(None, clean_instruction(str1), clean_instruction(str2)).ratio()

def get_instruction(item):
    """Lấy instruction từ một bản ghi dữ liệu."""
    return item.get("instruction", "")

def select_representative_instructions(items, similarity_threshold=0.8, strategy="longest", min_length_diff=3):
    """
    Chọn các instruction đại diện từ một nhóm các bản ghi tương tự.
    Chỉ giữ lại các instruction thực sự khác biệt, chọn bản ghi đại diện theo strategy.
    """
    selected = []
    if strategy == "longest":
        sorted_items = sorted(items, key=lambda x: len(get_instruction(x)), reverse=True)
    elif strategy == "shortest":
        sorted_items = sorted(items, key=lambda x: len(get_instruction(x)))
    else:  # first
        sorted_items = items
    
    for item in sorted_items:
        is_similar = False
        for s in selected:
            sim = calculate_similarity(get_instruction(item), get_instruction(s))
            len_diff = abs(len(get_instruction(item)) - len(get_instruction(s)))
            if sim >= similarity_threshold and len_diff <= min_length_diff:
                is_similar = True
                break
        if not is_similar:
            selected.append(item)
    return selected

def optimize_dataset(data, output_file, similarity_threshold=0.8, strategy="longest", min_length_diff=3):
    """
    Tối ưu hóa dataset bằng cách loại bỏ các bản ghi trùng lặp và các instruction tương tự.
    :param data: Danh sách các bản ghi dữ liệu.
    :param output_file: Đường dẫn file đầu ra để lưu dataset đã tối ưu.
    :param similarity_threshold: Ngưỡng độ tương đồng để coi là trùng lặp.
    :param strategy: Chiến lược chọn bản ghi đại diện ('longest', 'shortest', 'first').
    """
    print(f"Số lượng bản ghi gốc: {len(data)}")

    # Loại bỏ các bản ghi trùng lặp chính xác (instruction + input + output)
    unique_data = []
    seen = set()
    for item in data:
        instruction = get_instruction(item)
        input_val = item.get("input", "")
        output_val = item.get("output", "")
        key = json.dumps((clean_instruction(instruction), clean_instruction(input_val), json.dumps(output_val, sort_keys=True)))
        if key not in seen:
            unique_data.append(item)
            seen.add(key)
    print(f"Sau khi loại bỏ bản ghi trùng lặp chính xác: {len(unique_data)}")

    # Nhóm theo output
    output_groups = defaultdict(list)
    for item in unique_data:
        output_key = json.dumps(item["output"], sort_keys=True)
        output_groups[output_key].append(item)

    optimized_data = []
    for group in output_groups.values():
        representatives = select_representative_instructions(group, similarity_threshold, strategy, min_length_diff)
        optimized_data.extend(representatives)

    print(f"Số lượng bản ghi cuối cùng sau tối ưu hóa các instruction tương tự với cùng output: {len(optimized_data)}")
    print(
        f"Tổng số bản ghi giảm: {len(data) - len(optimized_data)} ({((len(data) - len(optimized_data)) / len(data) * 100):.2f}%)"
    )
    save_json_data(optimized_data, output_file)
    print(f"Đã lưu dataset đã tối ưu vào {output_file}")

def merge_datasets(file_list):
    """Hợp nhất nhiều file dataset JSON thành một danh sách duy nhất."""
    merged = []
    for file_path in file_list:
        print(f"Đang hợp nhất file: {file_path}")
        merged.extend(load_json_data(file_path))
    print(f"Tổng số bản ghi sau khi hợp nhất: {len(merged)}")
    return merged

def main():
    parser = argparse.ArgumentParser(description="Optimize and merge JSON datasets.")
    parser.add_argument(
        "input_files",
        nargs="*", # Cho phép 0 hoặc nhiều file
        default=[],
        help="Đường dẫn đến một hoặc nhiều file JSON đầu vào. Nếu không có, sẽ sử dụng tất cả các file .json trong ai-fine-tuning/dataset/V2-cleaned-data."
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=str(_SCRIPT_DIR / "dataset" / "v3" / "merged_cleaned_dataset_optimized.json"),
        help="Đường dẫn file đầu ra để lưu dataset đã tối ưu."
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.8,
        help="Ngưỡng độ tương đồng (0.0 - 1.0) để coi các instruction là giống nhau."
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["first", "longest", "shortest"],
        default="longest",
        help="Chiến lược chọn bản ghi đại diện khi có các instruction tương tự: 'first', 'longest', 'shortest'."
    )
    parser.add_argument(
        "--min_length_diff",
        type=int,
        default=3,
        help="Khác biệt độ dài tối thiểu giữa các instruction để coi là giống nhau (mặc định: 3)."
    )

    args = parser.parse_args()

    input_files = args.input_files
    output_file = args.output_file
    similarity_threshold = args.similarity_threshold
    strategy = args.strategy
    min_length_diff = args.min_length_diff

    # Nếu không có file input được cung cấp, lấy từ thư mục mặc định
    if not input_files:
        default_input_path = str(_SCRIPT_DIR / "dataset" / "V2-cleaned-data")
        if os.path.exists(default_input_path):
            input_files = [
                os.path.join(default_input_path, f)
                for f in os.listdir(default_input_path)
                if f.endswith(".json")
            ]
            if not input_files:
                print(f"Cảnh báo: Không tìm thấy file JSON nào trong thư mục mặc định: {default_input_path}")
                sys.exit(1)
        else:
            print(f"Lỗi: Thư mục input mặc định không tồn tại: {default_input_path}")
            sys.exit(1)

    print(f"Chiến lược chọn bản ghi: {strategy}")
    print(f"Ngưỡng độ tương đồng: {similarity_threshold}")
    print(f"Khác biệt độ dài tối thiểu: {min_length_diff}")
    print(f"File đầu ra: {output_file}")
    print(f"Các file đầu vào: {input_files}")

    if len(input_files) > 1:
        merged_data = merge_datasets(input_files)
        # Lưu file merged trước khi tối ưu
        merged_output_file = output_file.replace('.json', '_merged.json')
        save_json_data(merged_data, merged_output_file)
        print(f"Đã lưu file merged vào {merged_output_file}")
        optimize_dataset(merged_data, output_file, similarity_threshold, strategy, min_length_diff)
    else:
        data = load_json_data(input_files[0])
        optimize_dataset(data, output_file, similarity_threshold, strategy, min_length_diff)

if __name__ == "__main__":
    main()
