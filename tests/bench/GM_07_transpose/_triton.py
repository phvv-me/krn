"""GPU MODE problem 7 in Triton: the transpose as a tiled copy. Each program loads a BLOCK_M by BLOCK_N tile along the
input's rows and stores its `tl.trans` along the output's rows, the ragged edges masked; the load and store pointers
follow the block-pointer arithmetic of the Triton matmul tutorial (python/tutorials/03-matrix-multiplication.py,
revision v3.9.0). The tile is the fastest of 16 to 128 a side by 2, 4 or 8 warps at 4096 by 4096 on the RTX 4090,
ties within 1% going to the smaller tile, then to fewer warps."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK_M, BLOCK_N, WARPS = 16, 64, 2


@triton.jit
def transpose_kernel(out_ptr, x_ptr, m, n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    tile = tl.load(x_ptr + rows[:, None].to(tl.int64) * n + cols[None, :], mask=mask)
    tl.store(out_ptr + cols[:, None].to(tl.int64) * m + rows[None, :], tl.trans(tile), mask=tl.trans(mask))


def transpose(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty((n, m), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
    transpose_kernel[grid](out, x, m, n, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=WARPS)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(transpose)(hold(x, "cuda"))))
