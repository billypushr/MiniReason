# Externals
import torch
from pydantic import StrictBool, StrictInt
from torch import nn


class FeedForward(nn.Module):
    def __init__(
        self,
        embedding_dimension: StrictInt,
        hidden_dimension: StrictInt,
        data_type: torch.dtype,
        bias: StrictBool = False
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(
            in_features = embedding_dimension,
            out_features = hidden_dimension,
            dtype = data_type,
            bias = bias
        )
        self.fc2 = nn.Linear(
            in_features = embedding_dimension,
            out_features = hidden_dimension,
            dtype = data_type,
            bias = bias
        )
        self.fc3 = nn.Linear(
            in_features = hidden_dimension,
            out_features = embedding_dimension,
            dtype = data_type,
            bias = bias
        )

    def forward(
        self,
        input: torch.Tensor
    ) -> torch.Tensor:
        # weird implementation of FeedForward, it was new to be honest.
        fc1_output: torch.Tensor = self.fc1(input)
        fc2_output: torch.Tensor = self.fc2(input)
        intermediate_output: torch.Tensor = nn.functional.silu(fc1_output) * fc2_output
        return self.fc3(intermediate_output)


