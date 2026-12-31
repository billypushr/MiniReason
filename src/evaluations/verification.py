# Externals
from tokenize import TokenError

from pydantic import StrictBool, StrictInt, StrictStr
from sympy import simplify
from sympy.core.sympify import SympifyError
from sympy.parsing import sympy_parser as spp
from sympy.polys.polyerrors import PolynomialError

from src.evaluations.normalization import normalize_text

# Constants
PARSING_ERRORS = (
    SympifyError,
    SyntaxError,
    TypeError,
    AttributeError,
    IndexError,
    TokenError,
    ValueError,
    PolynomialError
)
# Yep, you're gonna encounter all these errors in math 500


def sympy_parser(
    expression: StrictStr | None,
    max_characters: StrictInt = 2000
):
    if expression is None or len(expression) > max_characters:
        return

    try:
        return spp.parse_expr(
            s = expression,
            transformations = (
                *spp.standard_transformations,
                spp.implicit_multiplication_application,
                # 2y -> 2*y
            ),
            evaluate = True
        )
    except PARSING_ERRORS:
        return


def equality_check(
    ground_truth: StrictStr,
    model_response: StrictStr,
) -> StrictBool:
    if ground_truth == model_response:
        return True

    truth = sympy_parser(ground_truth)
    response = sympy_parser(model_response)

    if truth is None or model_response is None:
        return False

    try:
        return simplify(truth - response) == 0
    except (SympifyError, TypeError):
        return False


def split_into_parts(text: StrictStr):
    result = [text]
    if text:
        if (len(text) > 2 and text[0] in '([' and text[-1] in ')]'
                and ',' in text[1:-1]):
            items = [part.strip() for part in text[1:-1].split(',')]
            if all(items):
                result = items
    else:
        result = []
    return result


def grade_answer(
    ground_truth: StrictStr,
    model_response: StrictStr,
) -> StrictBool:
    '''
    ...
    In addition, it also grades tuple-like mathematical expression
    equivalence.
    '''
    result = False
    if model_response is not None and ground_truth is not None:
        ground_truth_parts = split_into_parts(normalize_text(ground_truth))
        model_response_parts = split_into_parts(normalize_text(model_response))
        if (ground_truth_parts and model_response_parts
                and len(ground_truth_parts) == len(model_response_parts)):
            result = all(
                equality_check(ground_truth,
                               model_response) for ground_truth, model_response
                in zip(ground_truth_parts, model_response_parts)
            )
    return result
