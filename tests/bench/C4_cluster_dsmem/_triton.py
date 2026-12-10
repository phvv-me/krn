"""Correctness folder C4 (cluster and distributed shared memory) in Triton: each program, one block of 128 lanes, loads
its partner block's row (program id xor one) and stores it as its own. Triton launches clusters (num_ctas) but exposes
no distributed shared memory to a kernel, so the load of the partner's row from global memory stands in for the
dsmem.load between the two blocks of a cluster. The program-per-row grid of the fused softmax tutorial
(python/tutorials/02-fused-softmax.py, revision v3.9.0); the integer parts are taken on the host."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.C4_cluster_dsmem.common import paired_words

THREADS = 128


@triton.jit
def exchange_kernel(out_ptr, x_ptr, THREADS: tl.constexpr):
    block = tl.program_id(0)
    lanes = tl.arange(0, THREADS)
    tl.store(out_ptr + block * THREADS + lanes, tl.load(x_ptr + (block ^ 1) * THREADS + lanes))


def exchange(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    exchange_kernel[(x.shape[0],)](out, x, THREADS=THREADS, num_warps=4)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (values,) = data.inputs
    x = hold(paired_words(values), "cuda")
    data.check(to_numpy(bench(exchange)(x)).reshape(-1)[: values.size].astype(np.float64))
