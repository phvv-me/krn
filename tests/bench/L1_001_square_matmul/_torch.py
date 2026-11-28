"""KernelBench level 1, problem 1 in eager PyTorch: `torch.matmul` of two square matrices, on CUDA or MPS.
bfloat16 runs in torch's own kernel and returns bfloat16; float8_e4m3fn operands go straight into torch._scaled_mm
where the device runs it, else decode to float32; float4_e2m1fn decodes to float32, and both products are float32."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


class Scaled(Codec):
    """The codec with the unit scale `torch._scaled_mm` takes, made once a device so no call allocates it."""

    def __init__(self, device: str) -> None:
        super().__init__(device)
        self.unit = torch.ones((), device=device)


def matmul(codec: Scaled, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(codec.decode(a), codec.decode(b))


def scaled_matmul(codec: Scaled, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Two float8 operands into the fp8 GEMM with unit scales, float32 out; b is column-major for the GEMM."""
    return torch._scaled_mm(a, b.t().contiguous().t(), codec.unit, codec.unit, out_dtype=torch.float32)


def _product(codec: Scaled, a: torch.Tensor, b: torch.Tensor) -> partial[torch.Tensor]:
    """`scaled_matmul` for float8 operands where the device runs the fp8 GEMM at these shapes, else `matmul`."""
    if a.dtype is torch.float8_e4m3fn:
        try:
            scaled_matmul(codec, a, b)
        except AttributeError, NotImplementedError, RuntimeError:
            return partial(matmul, codec)
        return partial(scaled_matmul, codec)
    return partial(matmul, codec)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Scaled(name)
    a, b = (codec.hold(t) for t in data.inputs)
    data.check(to_numpy(bench(_product(codec, a, b))(a, b)))
