# Externals
import torch
from pydantic import StrictFloat, StrictInt

# =============================================================================
# RoPE implementation summary
#
#
# There are two common styles to implement RoPE, which are
# mathematically equivalent;
# they mainly differ in how the rotation matrix pairs dimensions.
#
# 1) Split-halves style (this repo, Hugging Face Transformers):
#
#   For hidden dim d = 4 (example):
#
#       [ x0   x1 | x2   x3 ]
#         │    │    │    │
#         ▼    ▼    ▼    ▼
#        cos  cos  sin  sin
#
#   Rotation matrix:
#
#       [ cosθ0   0    -sinθ0   0   ]
#       [  0    cosθ1    0    -sinθ1]
#       [ sinθ0   0     cosθ0   0   ]
#       [  0    sinθ1    0     cosθ1]
#
#   Here, the embedding dims are split into two halves and then
#   each one is rotated in blocks.
#
#
# 2) Interleaved (even/odd) style (original paper, Llama repo):
#
#   For hidden dim d = 4 (example):
#
#       [ x0   x1   x2   x3 ]
#         │    │    │    │
#         ▼    ▼    ▼    ▼
#        cos  sin  cos  sin
#
#   Rotation matrix:
#
#       [ cosθ0  -sinθ0   0       0    ]
#       [ sinθ0   cosθ0   0       0    ]
#       [  0        0    cosθ1  -sinθ1 ]
#       [  0        0    sinθ1   cosθ1 ]
#
#
#   Here, embedding dims are interleaved as even/odd cosine/sine pairs.
#
# Both layouts encode the same relative positions; the only difference is how
# dimensions are paired.
# =============================================================================


def compute_rope_parameters(
    head_dimension: StrictInt,
    theta_base: StrictFloat = 10_000.0,
    context_length: StrictInt = 4096,
    data_type: torch.dtype = torch.float32
):
    assert head_dimension % 2 == 0, 'Embedding dimension must be even'

    # Compute the inverse frequencies
    inv_freq = 1.0 / (
        theta_base**(
            torch.arange(0,
                         head_dimension,
                         2,
                         dtype = data_type)[:(head_dimension // 2)].float() /
            head_dimension
        )
    )

    # Generate position indicies
    positions = torch.arange(context_length, dtype = data_type)

    # Compute the angles
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    # Shape: (context_length, head_dim // 2)

    # Expand the angles to match the head_dimension
    angles = torch.cat([angles, angles], dim = 1)
    # Shape: (context_length, head_dim)

    # Precompute the angles
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def apply_rope(
    input: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    offset: StrictInt = 0,
):
    _, _, sequence_length, head_dimension = input.shape
    assert head_dimension % 2 == 0, 'Head dimension must be even'

    # Split input into first half and second half
    first_half = input[..., :head_dimension // 2]
    second_half = input[..., head_dimension // 2:]

    # Adjust sin and cos shapes
    cos = cos[offset:offset + sequence_length, :].unsqueeze(0).unsqueeze(0)
    # Shape: (1, 1, sequence_length, head_dimension)
    sin = sin[offset:offset + sequence_length, :].unsqueeze(0).unsqueeze(0)

    # Apply the rotary transformation
    rotated = torch.cat((-second_half, first_half), dim = -1)
    rotated_input = (input * cos) + (rotated * sin)

    # It's ok to use lower-precision after applying cos and sin rotation
    return rotated_input.to(dtype = input.dtype)
