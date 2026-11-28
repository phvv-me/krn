"""KernelBench level 1, problem 4 in Triton: the matrix-vector product y = A @ x, returned as a column.

A bandwidth-bound row reduction, not a GEMM: the masked loads and tl.sum of the Triton fused-softmax tutorial
(python/tutorials/02-fused-softmax.py, revision v3.9.0), one program per tile of rows walking K in tiles, each lane
keeping a float32 partial of its column of the tile and the partials summed once at the end. Row offsets in int64,
since A passes 2**31 elements at kb."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK_M = 2
BLOCK_K = 2048


@triton.jit
def matvec_kernel(y_ptr, a_ptr, x_ptr, M, K, stride_am, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    a_rows = a_ptr + rows.to(tl.int64)[:, None] * stride_am
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for start in range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        a = tl.load(a_rows + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        x = tl.load(x_ptr + cols, mask=col_mask, other=0.0)
        acc += a * x[None, :]
    tl.store(y_ptr + rows, tl.sum(acc, axis=1), mask=row_mask)


def matvec(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    y = torch.empty((m, 1), device=a.device, dtype=torch.float32)
    matvec_kernel[(triton.cdiv(m, BLOCK_M),)](y, a, x, m, k, a.stride(0), BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, num_warps=8)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, x = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matvec)(a, x)))
