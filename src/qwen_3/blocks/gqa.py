# Externals
import torch
from pydantic import StrictBool, StrictInt
from torch import nn

# Internals
from src.qwen_3.blocks.rms_norm import RMSNorm
from src.qwen_3.blocks.rope import apply_rope


class GroupedQueryAttention(nn.Module):
    number_of_heads: StrictInt
    number_of_kv_groups: StrictInt
    group_size: StrictInt
    head_dimension: StrictInt
    output_dimension: StrictInt

    def __init__(
        self,
        in_dimension: StrictInt,
        number_of_heads: StrictInt,
        number_of_kv_groups: StrictInt,
        head_dimension: StrictInt | None = None,
        qk_norm: StrictBool = False,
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
            assert in_dimension % number_of_heads == 0, 'in_dimension must ' \
            'be divisible by number of heads if not set!'
            head_dimension = in_dimension // number_of_heads

        self.head_dimension = head_dimension
        self.output_dimension = number_of_heads * head_dimension

    def setup_linear_layers(
        self,
        in_dimension: StrictInt,
        data_type: torch.dtype | None = None,
        bias: StrictBool = False
    ) -> None:
        self.W_query = nn.Linear(
            in_dimension,
            self.output_dimension,
            bias = bias,
            dtype = data_type
        )
        # grouped query attention groups queries and lets queries
        # in the same group use the same key & values to lower the
        # memory usage bandwidth & throughput.
        self.W_key = nn.Linear(
            in_dimension,
            self.number_of_kv_groups * self.head_dimension,
            bias = bias,
            dtype = data_type
        )
        self.W_value = nn.Linear(
            in_dimension,
            self.number_of_kv_groups * self.head_dimension,
            bias = bias,
            dtype = data_type
        )
        self.out_proj = nn.Linear(
            self.output_dimension,
            in_dimension,
            bias = bias,
            dtype = data_type
        )

    def setup_qk_norm(self, qk_norm: StrictBool, eps = 1e-6):
        if qk_norm:
            self.q_norm = RMSNorm(
                embedding_dimension = self.head_dimension,
                eps = eps
            )
            self.k_norm = RMSNorm(
                embedding_dimension = self.head_dimension,
                eps = eps
            )
        else:
            self.q_norm = self.k_norm = None

    def forward(
        self,
        input: torch.Tensor,
        mask: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        starting_position: StrictInt = 0,
        cache = None
    ):
        batch_size, number_of_tokens, _ = input.shape

        # Apply projection
        queries: torch.Tensor = self.W_query(input)
        # ^___ (b, number_of_tokens, number_of_heads * head_dimension)
        keys = self.W_key(input)
        # ^___ (b, number_of_tokens, number_of_kv_groups * head_dimension)
        values = self.W_value(input)
        # ^___ (b, number_of_tokens, number_of_kv_groups * head_dimension)

        # Reshape
        queries = queries.view(
            batch_size,
            number_of_tokens,
            self.number_of_heads,
            self.head_dimension
        ).transpose(1,
                    2)
        new_keys = keys.view(
            batch_size,
            number_of_tokens,
            self.number_of_kv_groups,
            self.head_dimension
        ).transpose(1,
                    2)
        new_values = values.view(
            batch_size,
            number_of_tokens,
            self.number_of_kv_groups,
            self.head_dimension
        ).transpose(1,
                    2)

        # Optional normalization
        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            new_keys = self.k_norm(new_keys)

        # Apply RoPE
        queries = apply_rope(
            input = queries,
            sin = sin,
            cos = cos,
            offset = starting_position
        )
        new_keys = apply_rope(
            input = new_keys,
            sin = sin,
            cos = cos,
            offset = starting_position
        )

        if cache is not None:
            previous_keys, previous_values = cache
            keys = torch.cat([previous_keys, new_keys], dim = 2)
            values = torch.cat([previous_values, new_values], dim = 2)
        else:
            starting_position = 0  # reset RoPE
            keys, values = new_keys, new_values
        next_cache = (keys, values)

        # Expand K and V to match the number of heads
        keys = keys.repeat_interleave(self.group_size, dim = 1)
        values = values.repeat_interleave(self.group_size, dim = 1)

        # Attention
        attention_scores = queries @ keys.transpose(2, 3)
        attention_scores = attention_scores.masked_fill(mask, -torch.inf)
        attention_weights = torch.softmax(
            attention_scores / self.head_dimension**0.5,
            dim = -1
        )

        context = (attention_weights @ values).transpose(
            1,
            2
        ).reshape(batch_size,
                  number_of_tokens,
                  self.output_dimension)
        return self.out_proj(context), next_cache

    def __call__(
        self,
        input: torch.Tensor,
        mask: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        starting_position: StrictInt = 0,
        cache = None
    ):
        return self.forward(
            input = input,
            mask = mask,
            sin = sin,
            cos = cos,
            starting_position = starting_position,
            cache = cache
        )
