# Externals
import torch
from pydantic import StrictBool

# Internals
from qwen_3.model import Qwen3Model
from src.qwen_3.blocks.kv_cache import KVCache


def run_inference(
    model: Qwen3Model,
    token_ids: torch.Tensor,
    next_token: torch.Tensor | None,
    enable_kv_caching: StrictBool,
    cache: KVCache | None,
):
    if not enable_kv_caching:
        output = model(token_ids)[:, -1]
    else:
        if next_token is None:
            output = model(
                input = token_ids,
                #   ______^
                # With KV Cache enabled, in the first round we give model the
                # whole input.
                cache = cache
            )[:,
              -1]  # <- Scores of the last token
        else:
            output = model(
                input = next_token,
                #   ______^
                # After that we just use the next token for the input and the
                # rest is already stored inside the kv cache.
                cache = cache
                #   ______^
            )[:,
              -1]

    return torch.argmax(input = output, dim = -1, keepdim = True)
