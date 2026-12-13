# Externals
from torch import nn

# Internals
from qwen_3.config import Config
from src.qwen_3.blocks import TransformerBlock


class Qwen3Model(nn.Module):
    def __init__(
        self,
        config: Config,
    ) -> None:
        super().__init__()

        # Model parameters
        self.token_embedding = nn.Embedding(
            num_embeddings = config.vocabulary_size,
            embedding_dim = config.embedding_dimension,
            dtype = config.data_type
        )

        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(config) for _ in range(config.number_of_layers)
            ]
        )
