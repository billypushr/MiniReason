# Externals
import re
from typing import Literal

from pydantic import StrictInt, StrictStr

# Constants
RE_NUMBER = re.compile(r'-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
# In this case, the regex pattern is designed to recognize numbers,
# including fractions, decimals and scientific notation.


def parse_braces(text: StrictStr, current_index: StrictInt):
    current_index += 1
    brace_depth = 1
    content_start_index = current_index

    while current_index < len(text) and brace_depth > 0:
        char = text[current_index]
        if char == '{':
            brace_depth += 1
        elif char == '}':
            brace_depth -= 1
        current_index += 1

    return current_index, brace_depth, content_start_index


def get_last_boxed(text: StrictStr) -> StrictStr | None:
    boxed_start_idx = text.rfind(r'\boxed')
    if boxed_start_idx == -1:
        return

    current_index = boxed_start_idx + len(r'\boxed')

    while current_index < len(text) and text[current_index].isspace():
        current_index += 1

    if current_index >= len(text) or text[current_index] != '{':
        return

    current_index, brace_depth, content_start_index = parse_braces(
        text,
        current_index
    )

    if brace_depth != 0:
        return

    return text[content_start_index:current_index - 1]


def extract_final_candidate(
    text: StrictStr | None,
    fallback: Literal[
        'number_then_full', # last simple number otherwise whole text
        'number_only', # last simple number otherwise ''
        'none' # boxed content otherwise ''
    ] = 'number_then_full'
):
    result = ''

    if not text:
        return result

    if boxed := get_last_boxed(text):
        result = boxed.strip().strip('$ ')

    elif fallback in ('number_then_full', 'number_only'):
        match = RE_NUMBER.findall(text)
        if match:
            result = match[-1]  # use the last number
        elif fallback == 'number_then_full':
            result = text  # return whole number if not number is found

    return result
