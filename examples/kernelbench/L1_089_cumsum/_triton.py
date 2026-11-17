"""KernelBench level 1, problem 89 in Triton: the cumulative sum along each row, one
program per row. The row is scanned in 1024-element chunks with tl.cumsum, and the chunk
total is carried into the next chunk: the blocked loop of the fused softmax, with the
running state a sum."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

BLOCK = 1024


@triton.jit
def cumsum_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    row = tl.program_id(0) * length
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    for start in range(0, length, BLOCK):
        idx = start + cols
        x = tl.load(x_ptr + row + idx, mask=idx < length, other=0.0)
        tl.store(y_ptr + row + idx, tl.cumsum(x, 0) + carry, mask=idx < length)
        carry += tl.sum(x, 0)


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cumsum_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
