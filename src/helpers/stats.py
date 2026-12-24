# Externals
from typing import NamedTuple

import torch
from pydantic import StrictFloat

# Internals
from src.qwen_3.blocks.tokenizer import Qwen3Tokenizer


class Stats(NamedTuple):
    token_per_second: StrictFloat
    total_time: StrictFloat
    max_memory_allocated: StrictFloat | None


def generate_stats(
    output_token_ids: torch.Tensor,
    tokenizer: Qwen3Tokenizer,
    start_time: StrictFloat,
    end_time: StrictFloat,
):
    total_time = end_time - start_time
    token_per_second = output_token_ids.numel() / total_time

    if torch.cuda.is_available():
        torch.cuda.synchronize()

        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
    else:
        max_mem_gb = None

    return Stats(
        total_time = total_time,
        token_per_second = token_per_second,
        max_memory_allocated = max_mem_gb,
    )
