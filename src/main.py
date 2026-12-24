# Externals
import time
from pathlib import Path

import torch

# Internals
from helpers.device import get_device
from helpers.stats import generate_stats
from inference import compile_model, load_model
from qwen_3.blocks.tokenizer import Qwen3Tokenizer
from stream import stream_model

# Constants
WEIGHTS_PATH = 'weights'
MODEL_FILE = Path(WEIGHTS_PATH) / 'qwen3-0.6B-base.pth'
TOKENIZER_FILE_PATH = Path(WEIGHTS_PATH) / 'tokenizer-base.json'
DEVICE = get_device()


def main():
    tokenizer = Qwen3Tokenizer(tokenizer_path = TOKENIZER_FILE_PATH)
    model = load_model(
        model_file = MODEL_FILE,
        device = DEVICE,
    )

    prompt = 'Write a short essay about large language models.'

    input_token_ids_tensor = torch.tensor(
        tokenizer.encode(prompt),
        device = DEVICE
    ).unsqueeze(0)

    max_new_tokens = 512

    print('-> Compiling the model...\n')
    compiled_model = compile_model(model)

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
            print(
                tokenizer.decode(token_id),
                end = '',
                flush = True
            )
            next_token_id = token.squeeze(0)
            generated_ids.append(next_token_id)

        end = time.time()

        stats = generate_stats(
            output_token_ids = torch.cat(
                generated_ids,
                dim = 0
            ),
            tokenizer = tokenizer,
            start_time = start,
            end_time = end
        )
        print(
            '\n\n'
            '-> Stats: \n'
            f'-> Total generation time: {stats.total_time:.3f} s\n'
            f'-> Token per seconds: {stats.token_per_second:.3f} t/s\n'
            f'-> Max memory allocated (VRAM): {stats.max_memory_allocated:.3f} GB\n'
        )

if __name__ == '__main__':
    main()
