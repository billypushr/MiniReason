# Externals
import torch
from pydantic import StrictBool


def get_device(
    enable_tensor_cores: StrictBool = True
) -> torch.device:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'-> Using NVIDIA CUDA GPU: {torch.cuda.get_device_name(0)}')

        if enable_tensor_cores:
            major, minor = map(
                int,
                torch.__version__.split('.')[:2]
            )
            if (major, minor) >= (2, 9):
                torch.backends.cuda.matmul.fp32_precision = 'tf32'
                torch.backends.cudnn.conv.fp32_precision = 'tf32'  # type: ignore
            else:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print('-> Using Apple silicon GPU (MPS)')

    elif torch.xpu.is_available():
        device = torch.device('mps')
        print(f'-> Using Intel GPU: {torch.xpu.get_device_name(0)}')

    else:
        device = torch.device('cpu')
        print('-> Using CPU')

    return device
