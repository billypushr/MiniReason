# Externals
import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import StrictBool, StrictInt

# Internals
from evaluations.extraction import extract_final_candidate
from evaluations.math500 import load_math500_evaluation_set

# Internals
from evaluations.models import (
    Math500EvaluationResult,
    ReasoningEvaluationDetail,
)
from evaluations.prompt import convert_prompt_to_tensor, render_prompt
from evaluations.verification import grade_answer
from generation.invokation import invoke_model
from qwen_3.blocks.tokenizer import Qwen3Tokenizer


def run_math500_evaluation_suit(
    model,
    tokenizer: Qwen3Tokenizer,
    device: torch.device,
    max_new_tokens: StrictInt,
    verbose: StrictBool,
    to_run: StrictInt
) -> list[Math500EvaluationResult]:
    evaluation_suit = load_math500_evaluation_set()[:to_run]
    results: list[Math500EvaluationResult] = []
    for case in evaluation_suit:
        prompt = render_prompt(case.problem)
        generation = invoke_model(
            model = model,
            tokenizer = tokenizer,
            input_token_ids_tensor = convert_prompt_to_tensor(
                tokenizer = tokenizer,
                device = device,
                prompt = prompt
            ),
            max_new_tokens = max_new_tokens,
            verbose = verbose
        )
        prediction = extract_final_candidate(generation)
        is_correct = grade_answer(case.answer, prediction)
        results.append(
            Math500EvaluationResult(
                is_correct = is_correct,
                ground_truth = case.answer,
                predicted = prediction,
                unique_id = case.unique_id
            )
        )
    return results


def get_evaluation_details(
    model: Literal['base',
                   'reasoning'],
    results: list[Math500EvaluationResult]
) -> ReasoningEvaluationDetail:
    num_correct = 0
    for r in results:
        if not r.is_correct:
            continue
        num_correct += 1
    return ReasoningEvaluationDetail(
        model = model,
        reasoning_score = num_correct / len(results),
        number_of_correct_answers = num_correct,
        number_of_problems = len(results),
        number_of_wrong_answers = len(results) - num_correct
    )


def save_evaluation_results_as_json(
    model: Literal['base',
                   'reasoning'],
    results: list[Math500EvaluationResult],
) -> None:
    results_suit_path = Path(__file__).parents[2] / 'evals' / \
        f'qwen3_{model}_evaluation_results.json'

    reasoning_score = get_evaluation_details(model, results)
    with open(results_suit_path, 'w') as f:
        json.dump(
            {
                'details': reasoning_score.model_dump(),
                'results': [r.model_dump() for r in results],
            },
            f,
            indent = 4
        )
