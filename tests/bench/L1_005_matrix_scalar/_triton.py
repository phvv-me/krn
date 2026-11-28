"""KernelBench level 1, problem 5 in Triton: the matrix times the scalar 3.14.

The flat elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0),
1024 lanes per program over the flattened matrix with int64 offsets and a mask; float32 throughout, the scalar a float32
constant as torch rounds it."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def scale_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, x * 3.14, mask=mask)


def matrix_scalar(a: torch.Tensor) -> torch.Tensor:
    n = a.numel()
    y = torch.empty_like(a)
    scale_kernel[(triton.cdiv(n, BLOCK),)](y, a, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (a,) = data.inputs
    data.check(to_numpy(bench(matrix_scalar)(hold(a, "cuda"))))
