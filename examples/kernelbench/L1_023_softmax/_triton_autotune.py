"""KernelBench level 1, problem 23 in Triton with autotuning: the softmax of each row, one program per row. The row
streams through BLOCK-column blocks, carrying its running maximum and scaled sum, and a second pass writes the
normalized values. The tutorial's row kernel has no config set, so the tuned parameters are its block size and warp
count, keyed by the row length. The first call tunes, outside the timed call."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (1024, 2048, 4096, 8192) for w in (4, 8)]


@triton.autotune(configs=CONFIGS, key=["n_cols"])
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
    softmax_kernel[(x.shape[0],)](y, x, x.shape[1])
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
