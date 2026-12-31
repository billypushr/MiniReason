# Externals
from pathlib import Path

import torch
from pydantic import StrictBool, StrictInt, StrictStr

# Internals
from evaluations.models import EvaluationCase, EvaluationResult
from generation.invokation import invoke_model
from qwen_3.blocks.tokenizer import Qwen3Tokenizer

# Constants
EVAL_SUIT_PATH = Path(__file__).parents[2] / 'evals' / Path('suit')
RESULTS_SUIT_PATH = Path(__file__).parents[2] / 'evals' / Path('qwen3_results')


def run_evaluation_suit(
    model,
    tokenizer: Qwen3Tokenizer,
    device: torch.device,
    max_new_tokens: StrictInt,
    verbose: StrictBool,
    eval_suit_path: Path = EVAL_SUIT_PATH,
    results_suit_path: Path = RESULTS_SUIT_PATH
):
    results: dict[StrictStr, EvaluationResult] = {}
    for case in eval_suit_path.iterdir():
        if case.suffix != '.json':
            continue

        with open(case, 'rb') as f:
            validated_case = EvaluationCase.model_validate_json(f.read())

        input_token_ids_tensor = torch.tensor(
            data = tokenizer.encode(validated_case.prompt),
            device = device
        ).unsqueeze(dim = 0)

        response = invoke_model(
            model = model,
            tokenizer = tokenizer,
            input_token_ids_tensor = input_token_ids_tensor,
            max_new_tokens = max_new_tokens,
            verbose = verbose
        )

        results.update(
            {
                case.name: EvaluationResult(
                    index = validated_case.index,
                    result = response
                )
            }
        )

    for name, result in results.items():
        dumped = result.model_dump_json(indent = 4)
        with open(results_suit_path / name, 'w') as f:
            f.write(dumped)
