import torch
from pydantic import StrictInt


def apply_rope(
    input: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    offset: StrictInt = 0,
):
    _, _, sequence_length, head_dimension = input.shape
    assert head_dimension % 2 == 0, 'Head dimension must be even'

    # Split input into first half and second half
    first_half = input[..., : head_dimension // 2]
    second_half = input[..., head_dimension // 2:]

    # Adjust sin and cos shapes
    cos = cos[offset:offset + sequence_length, 1].unsqueeze(0).unsqueeze(0)
    # Shape: (1, 1, sequence_length, head_dimension)
    sin = sin[offset:offset + sequence_length, 1].unsqueeze(0).unsqueeze(0)

    # Apply the rotary transformation
    rotated = torch.cat((-second_half, first_half), dim = -1)
    rotated_input = (input * cos) + (rotated * sin)

    # It's ok to use lower-precision after applying cos and sin rotation
    return rotated_input.to(dtype = input.dtype)
