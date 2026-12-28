# Externals
from pathlib import Path
from typing import Literal

import torch
from pydantic import StrictBool, StrictStr

# Internals
from qwen_3.blocks.tokenizer import Qwen3Tokenizer
from qwen_3.model import Qwen3Model
from qwen_3.utils.config import Config
from qwen_3.utils.downloaders import download_qwen3_small


def load_model(
    model_path: Path,
    config: Config,
    device: torch.device,
    apply_model_compilation: StrictBool
):
    model = Qwen3Model(config = config)
    model.load_state_dict(state_dict = torch.load(f = model_path))
    model.to(device)

    if apply_model_compilation:
        model = compile_model(model)

    return model


def compile_model(model: Qwen3Model):
    major, minor = map(int, torch.__version__.split('.')[:2])
    if (major, minor) >= (2, 8):
        torch._dynamo.config.allow_unspec_int_on_nn_module = True

    return torch.compile(model)


def load_model_and_tokenizer(
    kind: Literal['base',
                  'reasoning'],
    config: Config,
    device: torch.device,
    apply_model_compilation: StrictBool,
    local_directory: StrictStr = 'weights'
):
    download_qwen3_small(
        kind = kind,
        tokenizer_only = False,
        output_directory = local_directory
    )
    tokenizer_path = Path(local_directory) / f'tokenizer-{kind!s}.json'
    model_path = Path(local_directory) / f'qwen3-0.6B-{kind!s}.pth'

    tokenizer = Qwen3Tokenizer(
        tokenizer_path = tokenizer_path,
        apply_chat_template = True,
        add_generation_prompt = True,
        add_thinking = True
    )

    model = load_model(
        model_path = model_path,
        config = config,
        device = device,
        apply_model_compilation = apply_model_compilation
    )

    return model, tokenizer
