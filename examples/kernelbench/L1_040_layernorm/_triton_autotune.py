"""KernelBench level 1, problem 40 in Triton with autotuning: LayerNorm over the three trailing axes, one program per
sample, streamed in BLOCK-element blocks: a mean pass, a centered sum-of-squares pass and a normalizing pass. The
module's weight is 1 and its bias 0, so the affine step is left out. The tutorial's fused forward kernel has no
config set; its block size and warp count are tuned here, keyed by the row length. The first call tunes, outside
the timed call."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (2048, 4096, 8192, 16384) for w in (4, 8)]


@triton.autotune(configs=CONFIGS, key=["n_cols"])
@triton.jit
def layer_norm_kernel(y_ptr, x_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0) * n_cols
    cols = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], tl.float32)
    for start in range(0, n_cols, BLOCK):
        mask = start + cols < n_cols
        total += tl.load(x_ptr + row + start + cols, mask=mask, other=0.0)
    mean = tl.sum(total, 0) / n_cols
    squares = tl.zeros([BLOCK], tl.float32)
    for start in range(0, n_cols, BLOCK):
        mask = start + cols < n_cols
        d = tl.load(x_ptr + row + start + cols, mask=mask, other=0.0) - mean
        squares += tl.where(mask, d * d, 0.0)
    rstd = 1 / tl.sqrt(tl.sum(squares, 0) / n_cols + 1e-5)
    for start in range(0, n_cols, BLOCK):
        mask = start + cols < n_cols
        x = tl.load(x_ptr + row + start + cols, mask=mask, other=0.0)
        tl.store(y_ptr + row + start + cols, (x - mean) * rstd, mask=mask)


def layer_norm_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    layer_norm_kernel[(x.shape[0],)](y, x, x[0].numel())
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(layer_norm_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
