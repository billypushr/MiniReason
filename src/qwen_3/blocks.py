# Externals
import torch
from pydantic import StrictInt
from torch import nn

# Internals
from qwen_3.config import Config


class GroupedQueryAttention(nn.Module):
    number_of_heads: StrictInt
    number_of_kv_groups: StrictInt
    group_size: StrictInt
    head_dimension: StrictInt
    out_dimension: StrictInt

    def __init__(
        self,
        in_dimension: StrictInt,
        number_of_heads: StrictInt,
        number_of_kv_groups: StrictInt,
        head_dimension: StrictInt | None = None,
        qk_norm: bool = False,
        data_type: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.setup_parameters(
            in_dimension,
            number_of_heads,
            number_of_kv_groups,
            head_dimension,
        )

        self.setup_linear_layers(
            in_dimension,
            data_type,
        )
        #   ^___ this function has sequential dependency to first function
        #   maybe fix later
        
        self.setup_qk_norm(qk_norm)


    def setup_parameters(
        self,
        in_dimension: StrictInt,
        number_of_heads: StrictInt,
        number_of_kv_groups: StrictInt,
        head_dimension: StrictInt | None = None,
    ) -> None:
        assert number_of_heads % number_of_kv_groups == 0, 'number_of_' \
        'heads should be divisible by number_of_kv_groups!'

        self.number_of_heads = number_of_heads
        self.number_of_kv_groups = number_of_kv_groups
        self.group_size = number_of_heads // number_of_kv_groups

        if head_dimension is None:
            assert in_dimension % number_of_heads == 0, 'in_dimension must be ' \
            'divisible by number of heads if not set!'
            head_dimension = in_dimension // number_of_heads

        self.head_dimension = head_dimension
        self.out_dimension = number_of_heads * head_dimension


    def setup_linear_layers(
        self,
        in_dimension: StrictInt,
        data_type: torch.dtype | None = None,
        bias: bool = False
    ) -> None:
        self.query_weights = nn.Linear(
            in_dimension,
            self.out_dimension,
            bias = bias,
            dtype = data_type
        )
        self.key_weights = nn.Linear(
            in_dimension,
            self.number_of_kv_groups * self.head_dimension,
            bias = bias,
            dtype = data_type
        )
        self.values_weights = nn.Linear(
            in_dimension,
            self.number_of_kv_groups * self.head_dimension,
            bias = bias,
            dtype = data_type
        )
        self.output_projection = nn.Linear(
            self.out_dimension,
            in_dimension,
            bias = bias,
            dtype = data_type
        )


    def setup_qk_norm(
        self,
        qk_norm: bool,
        eps = 1e-6
    ):
        if qk_norm:
            self.q_norm = nn.RMSNorm(
                self.head_dimension,
                eps = eps
            )
            self.k_norm = nn.RMSNorm(
                self.head_dimension,
                eps = eps
            )
        else:
            self.q_norm = self.k_norm = None


    def forward(
        self,
        input: torch.Tensor,
    ):
        number_of_batches, number_of_tokens, _ = input.shape

        # Apply projection
        queries = self.query_weights(input) 
        # ^___ (b, number_of_tokens, number_of_heads * head_dimension)
        keys = self.key_weights(input)
        # ^___ (b, number_of_tokens, number_of_kv_groups * head_dimension)
        values = self.values_weights(input)
        # ^___ (b, number_of_tokens, number_of_kv_groups * head_dimension)

        # Reshape 
        ...


class TransformerBlock(nn.Module):
    def __init__(
        self,
        config: Config
    ) -> None:
        super().__init__()

        self.attention = ...
