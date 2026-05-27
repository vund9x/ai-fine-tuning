"""
Script để tạo Modelfile cho Ollama từ model đã fine-tune bằng Unsloth.
"""
import os
from fine_tuning.config import Config
from unsloth import FastLanguageModel
import torch # Import torch để xử lý lỗi liên quan đến GPU/memory

def create_ollama_modelfile():
    """
    Load model đã fine-tune và tạo Modelfile tương thích với Ollama.
    """
    print("💾 Đang tạo và save Modelfile ...")

    model = None
    tokenizer = None
    try:
        # 1. Load model và tokenizer
        print(f"🔄 Đang load model từ: {Config.OUTPUT_DIR}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=Config.OUTPUT_DIR,
            max_seq_length=Config.MAX_LENGTH,
            dtype=Config.get_torch_dtype(),
            load_in_4bit=Config.LOAD_IN_4BIT,
        )
        print("✅ Model và tokenizer đã load thành công.")

        # 2. Chuyển sang chế độ inference và merge LoRA weights
        model = FastLanguageModel.for_inference(model)
        print("✅ Đã chuyển model sang chế độ inference và merge LoRA weights.")

        # 3. Lấy thông tin modelfile từ tokenizer
        modelfile_content = tokenizer.generate_ollama_modelfile()
        
        # 4. Ghi thông tin ra file Modelfile-auto
        output_dir = Config.MERGED_OUTPUT_DIR # Đặt Modelfile vào thư mục merged
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "Modelfile-auto")

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(modelfile_content)
        print(f"✅ Đã ghi thông tin modelfile vào {output_file}")
        print(f"📄 Modelfile content đã được ghi vào {output_file}")

    except FileNotFoundError:
        print(f"❌ Lỗi: Không tìm thấy thư mục model tại {Config.OUTPUT_DIR}. Vui lòng đảm bảo model đã được train và lưu.")
    except ImportError:
        print("❌ Lỗi: Thư viện Unsloth hoặc Transformers chưa được cài đặt. Vui lòng kiểm tra lại.")
    except Exception as e:
        print(f"❌ Lỗi không xác định khi tạo Modelfile: {e}")
    finally:
        # Dọn dẹp memory GPU
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("🧹 Đã dọn dẹp GPU memory.")

if __name__ == "__main__":
    create_ollama_modelfile()
