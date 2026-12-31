# Externals
from pathlib import Path

# Internals
from evaluations.reasoning import run_evaluation_suit
from helpers.device import get_device
from helpers.loading import load_model_and_tokenizer

# from helpers.stats import generate_stats
from src.qwen_3.utils.config import Config

# Constants
WEIGHTS_PATH = 'weights'
MODEL_FILE = Path(WEIGHTS_PATH) / 'qwen3-0.6B-base.pth'
TOKENIZER_FILE_PATH = Path(WEIGHTS_PATH) / 'tokenizer-base.json'
DEVICE = get_device()
CONFIG = Config()
MODEL_KIND = 'base'
MAX_NEW_TOKENS = 512


def main():
    compiled_model, tokenizer = load_model_and_tokenizer(
        kind = MODEL_KIND,
        config = CONFIG,
        device = DEVICE,
        apply_model_compilation = False,
    )

    run_evaluation_suit(
        model = compiled_model,
        tokenizer = tokenizer,
        device = DEVICE,
        max_new_tokens = MAX_NEW_TOKENS,
        verbose = False,
    )


if __name__ == '__main__':
    main()
    # from evaluations.extraction import extract_final_candidate
    # from evaluations.normalization import normalize_text
    # from evaluations.verification import sympy_parser
    #
    # print(
    #     sympy_parser(
    #         normalize_text(
    #             extract_final_candidate(
    #                 '28/6'
    #             )
    #         )
    #     )
    # )
