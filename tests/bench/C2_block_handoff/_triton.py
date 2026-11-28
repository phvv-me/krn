"""Correctness folder C2 (block hand-off) in Triton: one program per block scans its 256 integer parts with tl.cumsum
(python/triton/language/standard.py, revision v3.9.0), on the program-per-row grid of the fused softmax tutorial
(python/tutorials/02-fused-softmax.py). Triton exposes no shared memory to a kernel; its scan runs within each warp and
then hands the warp totals over through shared memory between barriers, which stands in for the folder's Hillis-Steele
steps. The integer parts are taken on the host, as the krn version takes them."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

THREADS = 256


@triton.jit
def scan_kernel(out_ptr, x_ptr, THREADS: tl.constexpr):
    offsets = tl.program_id(0) * THREADS + tl.arange(0, THREADS)
    tl.store(out_ptr + offsets, tl.cumsum(tl.load(x_ptr + offsets), 0))


def scan_blocks(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    scan_kernel[(x.shape[0],)](out, x, THREADS=THREADS, num_warps=8)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (values,) = data.inputs
    x = hold(np.floor(values).astype(np.int32), "cuda")
    data.check(to_numpy(bench(scan_blocks)(x)).reshape(-1).astype(np.float64))
