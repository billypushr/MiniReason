# Externals
from pathlib import Path

# Internals
from evaluations.reasoning import run_math500_evaluation_suit
from helpers.device import get_device
from helpers.loading import load_model_and_tokenizer

# from helpers.stats import generate_stats
from src.evaluations.reasoning import save_evaluation_results_as_json
from src.qwen_3.utils.config import Config

# Constants
WEIGHTS_PATH = 'weights'
MODEL_FILE = Path(WEIGHTS_PATH) / 'qwen3-0.6B-base.pth'
TOKENIZER_FILE_PATH = Path(WEIGHTS_PATH) / 'tokenizer-base.json'
DEVICE = get_device()
CONFIG = Config()
MODEL_KIND = 'reasoning'
MAX_NEW_TOKENS = 2048


def main():
    compiled_model, tokenizer = load_model_and_tokenizer(
        kind = MODEL_KIND,
        config = CONFIG,
        device = DEVICE,
        apply_model_compilation = False,
    )

    results = run_math500_evaluation_suit(
        model = compiled_model,
        tokenizer = tokenizer,
        device = DEVICE,
        max_new_tokens = MAX_NEW_TOKENS,
        verbose = True,
        to_run = 10
    )

    save_evaluation_results_as_json(MODEL_KIND, results)


if __name__ == '__main__':
    main()
