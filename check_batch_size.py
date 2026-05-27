import torch
from fine_tuning.config import Config

config = Config()
print(f"Max batch size supported: {torch.cuda.mem_get_info()[0] // (config.MAX_LENGTH * 4 * 1024)}")
