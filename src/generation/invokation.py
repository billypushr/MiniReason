# Externals
import torch
from pydantic import StrictBool, StrictInt, StrictStr

# Internals
from generation.stream import stream_model
from qwen_3.blocks.tokenizer import Qwen3Tokenizer


def invoke_model(
    model,
    tokenizer: Qwen3Tokenizer,
    input_token_ids_tensor: torch.Tensor,
    max_new_tokens: StrictInt,
    verbose: StrictBool
) -> StrictStr:
    generated_ids = []
    for token in stream_model(
        model = model,  # type: ignore
        token_ids = input_token_ids_tensor,
        max_new_tokens = max_new_tokens,
        enable_kv_caching = True,
        eos_token_id = tokenizer.eos_token_id
    ):
        token_id = token.squeeze(0).tolist()
        if verbose:
            print(tokenizer.decode(token_id), end = '', flush = True)
        next_token_id = token.squeeze(0)
        generated_ids.append(next_token_id)

    return tokenizer.decode(generated_ids)
