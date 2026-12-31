# Externals
from typing import Literal

from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt, StrictStr


class Math500EvaluationCase(BaseModel):
    problem: StrictStr
    solution: StrictStr
    answer: StrictStr
    subject: StrictStr
    level: StrictInt
    unique_id: StrictStr


class Math500EvaluationResult(BaseModel):
    is_correct: StrictBool
    ground_truth: StrictStr
    predicted: StrictStr
    unique_id: StrictStr


class ReasoningEvaluationDetail(BaseModel):
    model: Literal['base', 'reasoning']
    reasoning_score: StrictFloat
    number_of_problems: StrictInt
    number_of_correct_answers: StrictInt
    number_of_wrong_answers: StrictInt
