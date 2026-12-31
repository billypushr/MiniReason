# Externals
import json
from pathlib import Path

import requests
from pydantic import StrictBool

# Internals
from evaluations.models import Math500EvaluationCase

# Constants
EVAL_SUIT_PATH = Path(__file__).parents[2] / 'evals' / \
    'math500_evaluation_dataset.json'


def load_validated_eval(evaluation_path: Path) -> list[Math500EvaluationCase]:
    validated_evals: list[Math500EvaluationCase] = []
    with evaluation_path.open('r', encoding = 'utf-8') as f:
        eval_suit = json.load(f)
        for case in eval_suit:
            validated_case = Math500EvaluationCase.model_validate(case)
            validated_evals.append(validated_case)
    print(f'✓ loaded {len(validated_evals)} evaluation tests from Math 500.')
    return validated_evals


def load_math500_evaluation_set(
    local_path: Path = EVAL_SUIT_PATH,
    save_copy: StrictBool = True
):
    url = (
        'https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/'
        'main/ch03/01_main-chapter-code/math500_test.json'
    )

    if not local_path.exists():
        r = requests.get(url, timeout = 30)
        r.raise_for_status()

        data = r.json()
        with local_path.open('w', encoding = 'utf-8') as f:
            json.dump(data, f, indent = 4)

    return load_validated_eval(local_path)
