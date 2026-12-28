# Externals
import time
from pathlib import Path

import torch

# Internals
from helpers.device import get_device
from helpers.loading import load_model_and_tokenizer
from helpers.stats import generate_stats
from src.qwen_3.utils.config import Config
from stream import stream_model

# Constants
WEIGHTS_PATH = 'weights'
MODEL_FILE = Path(WEIGHTS_PATH) / 'qwen3-0.6B-base.pth'
TOKENIZER_FILE_PATH = Path(WEIGHTS_PATH) / 'tokenizer-base.json'
DEVICE = get_device()


def main():

    device = get_device()
    compiled_model, tokenizer = load_model_and_tokenizer(
        kind = 'reasoning',
        config = Config(),
        device = device,
        apply_model_compilation = True,
    )
    print(compiled_model)
    print(tokenizer)

    prompt = 'Write a short essay about large language models.'

    input_token_ids_tensor = torch.tensor(
        tokenizer.encode(prompt),
        device = DEVICE
    ).unsqueeze(0)

    max_new_tokens = 512

    print(f'\n-> Input: {prompt}\n')
    print('-> Output: \n')

    for i in range(3):
        start = time.time()
        generated_ids = []
        for token in stream_model(
            model = compiled_model,  # type: ignore
            token_ids = input_token_ids_tensor,
            max_new_tokens = max_new_tokens,
            enable_kv_caching = True,
            eos_token_id = tokenizer.eos_token_id
        ):
            token_id = token.squeeze(0).tolist()
            print(tokenizer.decode(token_id), end = '', flush = True)
            next_token_id = token.squeeze(0)
            generated_ids.append(next_token_id)

        end = time.time()

        stats = generate_stats(
            output_token_ids = torch.cat(generated_ids,
                                         dim = 0),
            tokenizer = tokenizer,
            start_time = start,
            end_time = end
        )
        print(
            '\n\n'
            '-> Stats: \n'
            f'-> Total generation time: {stats.total_time:.3f} s\n'
            f'-> Token per seconds: {stats.token_per_second:.3f} t/s\n'
            f'-> Max memory allocated (VRAM): {stats.max_memory_allocated:.3f}'
            ' GB\n'
        )


if __name__ == '__main__':
    main()
