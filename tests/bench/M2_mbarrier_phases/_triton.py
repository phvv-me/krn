"""Correctness folder M2 (mbarrier phases) in Triton: each lane doubles its integer part, then adds one, one block of
256 lanes per program, the flat grid of the vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0).
Triton exposes no mbarrier and no shared memory to a kernel (its mbarriers are Gluon's and the compiler's own); each
lane keeps its value in a register, so no phase has anything to order, and the two steps stand in for the folder's two
barrier phases. The integer parts are taken on the host."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

THREADS = 256


@triton.jit
def two_phases_kernel(out_ptr, x_ptr, n, THREADS: tl.constexpr):
    offsets = tl.program_id(0) * THREADS + tl.arange(0, THREADS)
    doubled = tl.load(x_ptr + offsets, mask=offsets < n, other=0) * 2
    tl.store(out_ptr + offsets, doubled + 1, mask=offsets < n)


def two_phases(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    two_phases_kernel[(triton.cdiv(x.numel(), THREADS),)](out, x, x.numel(), THREADS=THREADS, num_warps=8)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (values,) = data.inputs
    x = hold(np.floor(values).astype(np.int32).reshape(-1), "cuda")
    data.check(to_numpy(bench(two_phases)(x)).astype(np.float64))
