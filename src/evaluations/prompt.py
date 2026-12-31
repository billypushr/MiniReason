# Externals
import torch
from pydantic import StrictStr

# Internals
from qwen_3.blocks.tokenizer import Qwen3Tokenizer


def render_prompt(prompt: StrictStr) -> StrictStr:
    return (
        'You are a helpful math assistant.\n'
        'Answer the question and write the final result on a new line in this '
        'format:\n'
        '\\boxed{ANSWER}\n\n'
        f'Question:\n{prompt}\n\nAnswer:'
    )


def convert_prompt_to_tensor(
    tokenizer: Qwen3Tokenizer,
    device: torch.device,
    prompt: StrictStr
) -> torch.Tensor:
    return torch.tensor(
        data = tokenizer.encode(prompt),
        device = device
    ).unsqueeze(dim = 0)
