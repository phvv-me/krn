"""KernelBench level 1, problem 22 in Triton: the hyperbolic tangent.

The flat elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0),
1024 lanes per program over the flattened tensor with int64 offsets and a mask; float32 throughout, tanh from libdevice,
which tl lacks."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def tanh_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, libdevice.tanh(x), mask=mask)


def tanh(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    tanh_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(tanh)(hold(x, "cuda"))))
