# Externals
import torch
from pydantic import StrictBool, StrictFloat, StrictInt
from torch import nn


class RMSNorm(nn.Module):
    def __init__(
        self,
        embedding_dimension: StrictInt,
        eps: StrictFloat = 1e-6,
        bias: StrictBool = False,
        qwen3_compatible: StrictBool = True
    ) -> None:
        super().__init__()
        self.eps = eps
        self.qwen3_compatible = qwen3_compatible
        self.scale = nn.Parameter(torch.ones(embedding_dimension))
        self.shift = nn.Parameter(
            torch.zeros(embedding_dimension)
        ) if bias else None

    def forward(
        self,
        x: torch.Tensor
    ):
        input_dtype = x.dtype

        if self.qwen3_compatible:
            x = x.to(torch.float32)

        variance = x.pow(2).mean(dim = -1, keepdim = True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        norm_x = norm_x * self.scale

        if self.shift is not None:
            norm_x = norm_x + self.shift

        return norm_x.to(input_dtype)
