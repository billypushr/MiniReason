# Externals
from pathlib import Path

import torch
from pydantic import StrictBool, StrictInt, StrictStr

# Internals
from evaluations.extraction import extract_final_candidate
from evaluations.models import EvaluationCase, EvaluationResult
from evaluations.normalization import normalize_text
from generation.invokation import invoke_model
from qwen_3.blocks.tokenizer import Qwen3Tokenizer

# Constants
EVAL_SUIT_PATH = Path(__file__).parents[2] / 'evals' / Path('suit')
RESULTS_SUIT_PATH = Path(__file__).parents[2] / 'evals' / Path('qwen3_results')


def save_results_as_json(
    results: dict[StrictStr,
                  EvaluationResult],
    results_suit_path: Path = RESULTS_SUIT_PATH
) -> None:
    for name, result in results.items():
        dumped = result.model_dump_json(indent = 4)
        with open(results_suit_path / name, 'w') as f:
            f.write(dumped)


def load_validated_eval(case: Path) -> EvaluationCase:
    with open(case, 'rb') as f:
        validated_case = EvaluationCase.model_validate_json(f.read())
        return validated_case


# TODO: This helper should bot sit here, it's more general purpose
# and can be used in different places a lot.
def convert_prompt_to_tensor(
    tokenizer: Qwen3Tokenizer,
    device: torch.device,
    prompt: StrictStr
) -> torch.Tensor:
    return torch.tensor(
        data = tokenizer.encode(prompt),
        device = device
    ).unsqueeze(dim = 0)


def run_evaluation_suit(
    model,
    tokenizer: Qwen3Tokenizer,
    device: torch.device,
    max_new_tokens: StrictInt,
    verbose: StrictBool,
    eval_suit_path: Path = EVAL_SUIT_PATH,
    results_suit_path: Path = RESULTS_SUIT_PATH
) -> None:
    results: dict[StrictStr, EvaluationResult] = {}
    for case in eval_suit_path.iterdir():
        if case.suffix != '.json':
            continue

        validated_case = load_validated_eval(case)
        response = invoke_model(
            model = model,
            tokenizer = tokenizer,
            input_token_ids_tensor = convert_prompt_to_tensor(
                tokenizer = tokenizer,
                device = device,
                prompt = validated_case.prompt
            ),
            max_new_tokens = max_new_tokens,
            verbose = verbose
        )
        print(normalize_text(extract_final_candidate(response)))
        results.update(
            {
                case.name: EvaluationResult(
                    index = validated_case.index,
                    result = response
                )
            }
        )
    save_results_as_json(results, results_suit_path)
