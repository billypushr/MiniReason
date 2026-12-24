# Externals
import torch
from torch import nn

# Internals
from qwen_3.utils.config import Config
from src.qwen_3.blocks.kv_cache import KVCache
from src.qwen_3.blocks.rms_norm import RMSNorm
from src.qwen_3.blocks.rope import compute_rope_parameters
from src.qwen_3.blocks.transformer import TransformerBlock


class Qwen3Model(nn.Module):
    def __init__(
        self,
        config: Config,
    ) -> None:
        super().__init__()

        # Model parameters
        self.tok_emb = nn.Embedding(
            num_embeddings = config.vocabulary_size,
            embedding_dim = config.embedding_dimension,
            dtype = config.data_type
        )

        self.trf_blocks = nn.ModuleList(
            [
                TransformerBlock(config) for _ in range(config.number_of_layers)
            ]
        )

        self.final_norm = RMSNorm(
            embedding_dimension = config.embedding_dimension
        )

        self.out_head = nn.Linear(
            config.embedding_dimension,
            config.vocabulary_size,
            bias = False, # TODO: extract later
            dtype = config.data_type
        )

        cos, sin = compute_rope_parameters(
            head_dimension = config.head_dimension,
            theta_base = config.rope_base,
            context_length = config.context_length
        )

        self.register_buffer(
            'cos', cos, persistent = False
        )
        self.register_buffer(
            'sin', sin, persistent = False
        )

        self.config = config
        self.current_position = 0 # Track current position in KV Cache


    def forward(
        self,
        input: torch.Tensor,
        cache: KVCache | None = None
    ):
        # Forward pass
        token_embeddings = self.tok_emb(input)
        x = token_embeddings

        number_of_tokens = x.shape[1]
        position_start = self.current_position if cache else 0
        position_end = position_start + number_of_tokens

        if position_end > self.config.context_length:
            raise ValueError(
                f"Sequence length {position_end} exceeds the model's context "
                f'length of {self.config.context_length} tokens.'
            )

        if cache is not None:
            self.current_position = position_end
            mask = torch.triu(
                torch.ones(
                    position_end,
                    position_end,
                    device = x.device,
                    dtype = torch.bool,
                ),
                diagonal = 1
            )[position_start:position_end, :position_end]
        else:
            mask = torch.triu(
                torch.ones(
                    number_of_tokens,
                    number_of_tokens,
                    device = x.device,
                    dtype = torch.bool,
                ),
                diagonal = 1
            )
        # Prefill (no cache): mask starts as (num_tokens, num_tokens)
        # Cached decoding: mask starts as (num_tokens, prev_k_number_tokens + num_tokens)
        #
        # We add two leading dimensions so the mask becomes
        # (1, 1, num_tokens, num_tokens) during prefill and
        # (1, 1, num_tokens, total_key_tokens) during cached decoding.
        # These extra dimensions let PyTorch broadcast the same mask
        # across all batches and attention heads when applying it to
        # attn_scores of shape (batch, num_heads, num_tokens, total_key_tokens).
        mask = mask[None, None, :, :]  # broadcast mask

        for index, block in enumerate(self.trf_blocks):
            block_cache = cache.get(index) if cache else None
            x, new_block_cache = block(
                x, mask, self.sin, self.cos,
                starting_position = position_start,
                cache = block_cache
            )

            if cache is not None:
                cache.update(index, new_block_cache)

        x = self.final_norm(x)
        logits = self.out_head(x.to(self.config.data_type))

        return logits

    def __call__(
        self,
        input: torch.Tensor,
        cache: KVCache | None = None
    ):
        return self.forward(input = input, cache = cache)


    def reset_kv_cache(self):
        self.current_position = 0
