# Applies a normalization/canonicalization to make sure
# Our checking system is robust to possible answer variants

# Externals
import re

from pydantic import StrictStr

# Constants
LATEX_FIXES = [  # Latex formatting to be replaced
    (r'\\left\s*', ''),
    (r'\\right\s*', ''),
    (r'\\,|\\!|\\;|\\:', ''),
    (r'\\cdot', '*'),
    (r'\u00B7|\u00D7', '*'),
    (r'\\\^\\circ', ''),
    (r'\\dfrac', r'\\frac'),
    (r'\\tfrac', r'\\frac'),
    (r'°', ''),
]
RE_SPECIAL = re.compile(
    r'<\|[^>]+?\|>'
)  # strip chat special tokens like <|assistant|>
SUPERSCRIPT_MAP = {
    '⁰': '0',
    '¹': '1',
    '²': '2',
    '³': '3',
    '⁴': '4',
    '⁵': '5',
    '⁶': '6',
    '⁷': '7',
    '⁸': '8',
    '⁹': '9',
    '⁺': '+',
    '⁻': '-',
    '⁽': '(',
    '⁾': ')',
}


# Helpers
def strip_special_tokens(text: StrictStr) -> StrictStr:
    return RE_SPECIAL.sub('', text).strip()


def strip_choice_label(text: StrictStr) -> StrictStr:
    # Strip leading multiple-choice labels
    # E.g., like 'c. 3' -> 3, or 'b: 2' -> 2
    match = re.match(r'^[A-Za-z]\s*[.:]\s*(.+)$', text)
    if match:
        return match.group(1)
    return text


def strip_degree_markers(text: StrictStr) -> StrictStr:
    # Remove angle-degree markers
    text = re.sub(r'\^\s*\{\s*\\circ\s*\}', '', text)  # ^{\circ}
    text = re.sub(r'\^\s*\\circ', '', text)  # ^\circ
    return text.replace('°', '')  # Unicode degree


def unwrap_text_command(text: StrictStr) -> StrictStr:
    # unwrap \text{...} if the whole string is wrapped
    match = re.match(r'^\\text\{(?P<x>.+?)\}$', text)
    if match:
        return match.group('x')
    return text


def strip_math_delimiters(text: StrictStr) -> StrictStr:
    # strip inline/display math wrappers \( \) \[ \]
    return re.sub(r'\\\(|\\\)|\\\[|\\\]', '', text)


def apply_latex_fixes(text: StrictStr) -> StrictStr:
    # light LaTeX canonicalization
    for pat, rep in LATEX_FIXES:
        text = re.sub(pat, rep, text)
    return text


def convert_superscripts(
    s: StrictStr,
    base: StrictStr | None = None
) -> StrictStr:
    converted = ''.join(SUPERSCRIPT_MAP.get(ch, ch) for ch in s)
    if base is None:
        return converted
    return f'{base}**{converted}'


def normalize_superscripts(text: StrictStr) -> StrictStr:
    # convert unicode superscripts into exponent form (e.g., 2² -> 2**2)
    text = re.sub(
        r'([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)',
        lambda match:
        convert_superscripts(match.group(2), base = match.group(1)),
        text,
    )
    return convert_superscripts(text)


def normalize_percent_and_dollar(text: StrictStr) -> StrictStr:
    # numbers/roots
    text = text.replace('\\%', '%').replace('$', '').replace('%', '')
    text = re.sub(
        r'\\sqrt\s*\{([^}]*)\}',
        lambda match: f'sqrt({match.group(1)})',
        text,
    )
    return re.sub(
        r'\\sqrt\s+([^\\\s{}]+)',
        lambda match: f'sqrt({match.group(1)})',
        text,
    )


def normalize_fractions(text: StrictStr) -> StrictStr:
    # fractions
    text = re.sub(
        r'\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}',
        lambda match: f'({match.group(1)})/({match.group(2)})',
        text,
    )
    return re.sub(
        r'\\frac\s+([^\s{}]+)\s+([^\s{}]+)',
        lambda match: f'({match.group(1)})/({match.group(2)})',
        text,
    )


def normalize_exponents_and_mixed_numbers(text: StrictStr) -> StrictStr:
    # exponent and mixed numbers
    text = text.replace('^', '**')
    return re.sub(
        r'(?<=\d)\s+(\d+/\d+)',
        lambda match: '+' + match.group(1),
        text,
    )


def strip_thousand_separators(text: StrictStr) -> StrictStr:
    # 1,234 -> 1234
    return re.sub(
        r'(?<=\d),(?=\d\d\d(\D|$))',
        '',
        text,
    )


def strip_braces(text: StrictStr) -> StrictStr:
    return text.replace('{', '').replace('}', '').strip()


def normalize_text(text: StrictStr) -> StrictStr:
    if not text:
        return ''

    text = strip_special_tokens(text)
    text = strip_choice_label(text)
    text = strip_degree_markers(text)
    text = unwrap_text_command(text)
    text = strip_math_delimiters(text)
    text = apply_latex_fixes(text)
    text = normalize_superscripts(text)
    text = normalize_percent_and_dollar(text)
    text = normalize_fractions(text)
    text = normalize_exponents_and_mixed_numbers(text)
    text = strip_thousand_separators(text)
    text = strip_braces(text)
    return text.lower()
