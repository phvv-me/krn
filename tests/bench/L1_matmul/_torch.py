"""KernelBench level 1, the products of a matrix in eager PyTorch: `torch.matmul`, a broadcast for a diagonal or a
scalar, and `torch.triu` or `torch.tril` over the product, on CUDA or MPS. float8_e4m3fn operands go straight into
torch._scaled_mm where the device runs it, else decode to float32, and the product is float32."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy

from tests.bench.L1_matmul.common import product_call


def product(
    a: torch.Tensor,
    b: torch.Tensor | None = None,
    triangle: str = "",
    diagonal: bool = False,
    scalar: float = 0.0,
    transposed: bool = False,
) -> torch.Tensor:
    if transposed:
        a = a.T
    if b is None:
        return a * scalar
    if diagonal:
        return a.unsqueeze(1) * b
    out = torch.matmul(a, b)
    if b.ndim == 1:
        return out.unsqueeze(1)
    return {"upper": torch.triu, "lower": torch.tril}[triangle](out) if triangle else out


def scaled_matmul(unit: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Two float8 operands into the fp8 GEMM with unit scales, float32 out; b is column-major for the GEMM."""
    return torch._scaled_mm(a, b.t().contiguous().t(), unit, unit, out_dtype=torch.float32)


def decoded_matmul(codec: Codec, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(codec.decode(a), codec.decode(b))


def _scaled(codec: Codec, a: torch.Tensor, b: torch.Tensor) -> partial[torch.Tensor]:
    """`scaled_matmul` where the device runs the fp8 GEMM at these shapes, else `decoded_matmul`."""
    unit = torch.ones((), device=a.device)
    try:
        scaled_matmul(unit, a, b)
    except AttributeError, NotImplementedError, RuntimeError:
        return partial(decoded_matmul, codec)
    return partial(scaled_matmul, unit)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    held = [codec.hold(x) for x in data.inputs]
    call = _scaled(codec, *held) if held[0].dtype is torch.float8_e4m3fn else product_call(product, data.params)
    data.check(to_numpy(bench(call)(*held)))
