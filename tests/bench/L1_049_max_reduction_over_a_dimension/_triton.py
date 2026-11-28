"""KernelBench level 1, problem 49 in Triton: the maximum over dimension 1.

The row reduction of the Triton fused-softmax tutorial (python/tutorials/02-fused-softmax.py, revision v3.9.0) with
the tile taken over the reduced axis, as in L1_047: one program per batch row and block of 256 columns folds dim1 a
32-row tile at a time into a running maximum tile in the input's type, padded with -inf, and reduces it once; int64
batch offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK_R = 32
BLOCK_C = 256


@triton.jit
def max_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R)
    plane = x_ptr + batch * dim1 * dim2
    acc = tl.full([BLOCK_R, BLOCK_C], float("-inf"), dtype=x_ptr.dtype.element_ty)
    for start in range(0, dim1, BLOCK_R):
        idx = start + rows
        tile = tl.load(
            plane + idx[:, None] * dim2 + cols[None, :],
            mask=(idx[:, None] < dim1) & (cols[None, :] < dim2),
            other=float("-inf"),
        )
        acc = tl.maximum(acc, tile)
    tl.store(y_ptr + batch * dim2 + cols, tl.max(acc, 0), mask=cols < dim2)


def max_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2)
    max_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=2
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_dim1)(hold(x, "cuda"))))
