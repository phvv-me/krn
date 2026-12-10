"""KernelBench level 1, problem 47 in Triton: the sum over dimension 1 with keepdim.
One program per batch row and column block folds the reduced axis a block of rows at a
time into a two-dimensional tile, then reduces the tile once: the row reduction of the
fused softmax with the tile taken over the reduced axis."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK_R = 64
BLOCK_C = 128


@triton.jit
def sum_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R)
    acc = tl.zeros([BLOCK_R, BLOCK_C], dtype=tl.float32)
    for start in range(0, dim1, BLOCK_R):
        idx = start + rows
        ptrs = x_ptr + batch * dim1 * dim2 + idx[:, None] * dim2 + cols[None, :]
        acc += tl.load(ptrs, mask=(idx[:, None] < dim1) & (cols[None, :] < dim2), other=0.0)
    tl.store(y_ptr + batch * dim2 + cols, tl.sum(acc, 0), mask=cols < dim2)


def sum_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, 1, dim2)
    sum_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=8
    )
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(sum_dim1)(hold(x, "cuda"))))
