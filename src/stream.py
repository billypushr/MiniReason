# Externals
import torch
from pydantic import StrictBool, StrictInt

# Internals
from src.inference import run_inference
from src.qwen_3.blocks.kv_cache import KVCache
from src.qwen_3.model import Qwen3Model


def resolve_kv_cache(
    model: Qwen3Model,
    enable_kv_caching: StrictBool,
):
    if enable_kv_caching:
        cache = KVCache(n_layers = model.config.number_of_layers)
        model.reset_kv_cache()
    else:
        cache = None
    return cache


@torch.inference_mode()
def stream_model(
    model: Qwen3Model,
    token_ids: torch.Tensor,
    max_new_tokens: StrictInt,
    enable_kv_caching: StrictBool = True,
    eos_token_id: StrictInt | None = None,
):
    model.eval()  # <- Eval mode enables deterministic behaviour for inference

    cache = resolve_kv_cache(model, enable_kv_caching)

    next_token = None
    for i in range(max_new_tokens):
        next_token = run_inference(
            model = model,
            token_ids = token_ids,
            next_token = next_token,
            enable_kv_caching = enable_kv_caching,
            cache = cache
        )

        if (
            eos_token_id is not None and \
            torch.all(next_token == eos_token_id)
        ):
            break

        yield next_token

        if not enable_kv_caching:
            token_ids = torch.cat(
                [token_ids, next_token],
                dim = 1
            )
