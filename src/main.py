# Externals
from pathlib import Path

import torch

# Internals
from qwen_3.blocks.tokenizer import Qwen3Tokenizer
from qwen_3.utils.downloaders import download_qwen3_small
from src.qwen_3.model import Qwen3Model
from src.qwen_3.utils.config import Config

# Constants
DEVICE = torch.device('cuda')
WEIGHTS_PATH = 'weights'
TOKENIZER_FILE_PATH = Path(WEIGHTS_PATH) / 'tokenizer-base.json'
MODEL_FILE = Path(WEIGHTS_PATH) / 'qwen3-0.6B-base.pth'


def main():
    # download_qwen3_small(
    #     kind = 'base',
    #     tokenizer_only = False,
    #     output_directory = WEIGHTS_PATH
    # )
    # tokenizer = Qwen3Tokenizer(
    #     tokenizer_path = TOKENIZER_FILE_PATH
    # )
    model = Qwen3Model(config = Config())
    model.load_state_dict(
        state_dict = torch.load(MODEL_FILE)
    )
    model.to(DEVICE)
    print(model)


if __name__ == '__main__':
    main()
