"""KernelBench level 1, problem 23 in Triton: the softmax of each row, one program per row. The row streams through
4096-column blocks, carrying its running maximum and scaled sum, so one kernel serves any row length, and a second pass
writes the normalized values. The fused softmax of the Triton tutorial, with the row split into blocks."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup


@triton.jit
def softmax_kernel(y_ptr, x_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0) * n_cols
    cols = tl.arange(0, BLOCK)
    m = float("-inf")
    s = 0.0
    for start in range(0, n_cols, BLOCK):
        x = tl.load(x_ptr + row + start + cols, mask=start + cols < n_cols, other=float("-inf"))
        m_new = tl.maximum(m, tl.max(x, 0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m = m_new
    for start in range(0, n_cols, BLOCK):
        x = tl.load(x_ptr + row + start + cols, mask=start + cols < n_cols, other=float("-inf"))
        tl.store(y_ptr + row + start + cols, tl.exp(x - m) / s, mask=start + cols < n_cols)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    softmax_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=4096, num_warps=8)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
