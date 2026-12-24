# Exterals
import torch
from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt


class Config(BaseModel):
    '''
    Configuration for Qwen 3 0.6 billion parameteres model.
    '''
    vocabulary_size: StrictInt = 151_936
    context_length: StrictInt = 40_960
    embedding_dimension: StrictInt = 1024
    number_of_heads: StrictInt = 16
    number_of_layers: StrictInt = 28
    hidden_dimension: StrictInt = 3072
    # ^___ Size of intermediate steps in feedforward
    head_dimension: StrictInt = 128  # Size of the heads in GQA
    qk_norm: StrictBool = True
    number_of_kv_groups: StrictInt = 8
    rope_base: StrictFloat = 1_000_000.0  # The base in RoPE's "theta"
    data_type: torch.dtype = torch.bfloat16

    class Config:
        arbitrary_types_allowed = True
