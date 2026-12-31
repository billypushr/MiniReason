# Externals
from pydantic import BaseModel, StrictInt, StrictStr


class EvaluationCase(BaseModel):
    index: StrictInt
    prompt: StrictStr
    # expected: StrictStr


class EvaluationResult(BaseModel):
    index: StrictInt
    result: StrictStr
