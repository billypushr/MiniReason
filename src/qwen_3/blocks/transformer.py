# Externals
import torch
from pydantic import StrictInt
from torch import nn

# Internals
from qwen_3.blocks.feedforward import FeedForward
from qwen_3.blocks.gqa import GroupedQueryAttention
from qwen_3.blocks.rms_norm import RMSNorm
from qwen_3.utils.config import Config


class TransformerBlock(nn.Module):
    def __init__(
        self,
        config: Config
    ) -> None:
        super().__init__()

        self.attention = GroupedQueryAttention(
            in_dimension = config.embedding_dimension,
            number_of_heads = config.number_of_heads,
            head_dimension = config.head_dimension,
            number_of_kv_groups = config.number_of_kv_groups,
            qk_norm = config.qk_norm,
            data_type = config.data_type
        )
        self.feedforward = FeedForward(
            embedding_dimension = config.embedding_dimension,
            hidden_dimension = config.hidden_dimension,
            data_type = config.data_type
        )
        self.norm1 = RMSNorm(
            embedding_dimension = config.embedding_dimension,
            eps = 1e-6 
            # TODO: this number is hardcoded everywhere, extract to config
            # later...
        )
        self.norm2 = RMSNorm(
            embedding_dimension = config.embedding_dimension,
            eps = 1e-6 
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        starting_position: StrictInt = 0,
        cache = None
    ):
        # shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x, next_cache = self.attention(
            input = x,
            mask = mask,
            sin = sin,
            cos = cos,
            starting_position = starting_position,
            cache = cache
        )
        x = x + shortcut # add the original input back

        shortcut = x
        x = self.norm2(x)
        x = self.feedforward(x)
        x = x + shortcut

        return x, next_cache


    def __call__(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        starting_position: StrictInt = 0,
        cache = None
    ):
        return self.forward(
            x = x, 
            mask = mask,
            sin = sin,
            cos = cos,
            starting_position = starting_position,
            cache = cache
        )
