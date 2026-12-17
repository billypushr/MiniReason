# Externals
import re
from pathlib import Path

from pydantic import StrictBool, StrictStr, StrictInt
from tokenizers import Tokenizer


SPECIALS = [
    '<|endoftext|>',
    '<|im_start|>', '<|im_end|>',
    '<|object_ref_start|>', '<|object_ref_end|>',
    '<|box_start|>', '<|box_end|>',
    '<|quad_start|>', '<|quad_end|>',
    '<|vision_start|>', '<|vision_end|>',
    '<|vision_pad|>', '<|image_pad|>', '<|video_pad|>',
]


class Qwen3Tokenizer:
    def __init__(
        self,
        tokenizer_file_path: StrictStr = 'tokenizer_base.json',
        apply_chat_template: StrictBool = False,
        add_generation_prompt: StrictBool = False,
        add_thinking: StrictBool = False,
    ) -> None:
        self.specials = SPECIALS
        self.split_re = re.compile(r'(<\|[^>]+?\|>)')

        self.apply_chat_template = apply_chat_template
        self.add_generation_prompt = add_generation_prompt
        self.add_thinking = add_thinking

        tokenizer_path = Path(tokenizer_file_path)
        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f'Tokenizer file {tokenizer_file_path} not found. '
                "Please ensure it's available"
            )

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer = tokenizer.compile()
        self.special_to_id = {
            t: self.tokenizer.token_to_id(t) for t in self.specials
        }

        self.pad_token = '<|endoftext|>'
        self.pad_token_id = self.special_to_id.get(self.pad_token)

        file_name = tokenizer_path.name.lower()
        if 'base' in file_name and 'reasoning' not in file_name:
            self.eos_token = '<|endoftext|>'
        else:
            self.eos_token = '<|im_end|>'
        self.eos_token_id = self.special_to_id.get(self.eos_token)


    def wrap_chat(
        self,
        user_message: StrictStr,
    ):
        string = f'<|im_start|>user\n{user_message}<|im_end|>\n'
        if self.add_generation_prompt:
            string += "<|im_start|>assistant"
            if self.add_thinking:
                string += '\n<think>\n\n</think>\n\n'
        return string


    def encode(
        self,
        prompt: StrictStr,
        chat_wrapped = None
    ) -> list[StrictInt | None]:
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template

        stripped = prompt.strip()
        if stripped in self.special_to_id and '\n' not in stripped:
            return [self.special_to_id[stripped]]

        if chat_wrapped:
            prompt = self.wrap_chat(prompt)

        ids = []
        for part in filter(None, self.split_re.split(prompt)):
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
            else:
                ids.extend(self.tokenizer.encode(part).ids)
        return ids

    def decode(
        self,
        token_ids: list[StrictInt]
    ):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens = False
        )
