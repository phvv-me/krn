"""Correctness folder R1 in Triton: the inclusive and exclusive int32 cumulative sums, which wrap, in one program.

L1_089's row scan, the blocked loop of the fused softmax tutorial (python/tutorials/02-fused-softmax.py, revision
v3.9.0), over the one int32 vector: each 4096-element block, with eight warps, is scanned by tl.cumsum, the sum of
the earlier blocks is added, and the inclusive and the exclusive sum (the inclusive sum less the element) are written
side by side; Triton's int32 adds wrap as two's complement, so every partial sum wraps as the reference's does."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
MULTIPLIER = np.uint64(2654435761)


@triton.jit
def cumsums_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    carry = tl.zeros([], dtype=tl.int32)
    for start in range(0, length, BLOCK):
        idx = start + cols
        mask = idx < length
        x = tl.load(x_ptr + idx, mask=mask, other=0)
        inclusive = tl.cumsum(x, 0) + carry
        tl.store(y_ptr + 2 * idx, inclusive, mask=mask)
        tl.store(y_ptr + 2 * idx + 1, inclusive - x, mask=mask)
        carry += tl.sum(x, 0)


def cumsums(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty((x.shape[0], 2), device=x.device, dtype=torch.int32)
    cumsums_kernel[(1,)](y, x, x.shape[0], BLOCK=BLOCK, num_warps=8)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    data.check(to_numpy(bench(cumsums)(hold(values, "cuda"))).astype(np.float64))
