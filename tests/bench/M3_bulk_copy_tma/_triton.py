"""Correctness folder M3 (bulk copy) in Triton: each program copies one 256-element tile (1024 bytes) through tensor
descriptors, the host-built triton.tools.tensor_descriptor.TensorDescriptor of python/tutorials/09-persistent-matmul.py
(revision v3.9.0): desc.load brings the tile into shared memory with one TMA copy that completes on an mbarrier, and
desc.store writes it back out. TMA is the descriptor-driven form of the folder's cp.async.bulk. The integer parts are
taken on the host, as the krn version takes them.

Triton lowers tensor descriptors to cp.async.bulk.tensor (TMA) only on compute capability 9.0 and newer
(third_party/nvidia/backend/compiler.py, v3.9.0); below that the same code runs as ordinary loads and stores, with no
refusal, so this row stands for the bulk copy only on sm_90 and newer."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.tools.tensor_descriptor import TensorDescriptor

TILE = 256


@triton.jit
def copy_kernel(out_desc, x_desc, TILE: tl.constexpr):
    start = tl.program_id(0) * TILE
    out_desc.store([start], x_desc.load([start]))


def copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    descriptors = (TensorDescriptor(t, [n], [1], [TILE]) for t in (out, x))
    copy_kernel[(triton.cdiv(n, TILE),)](*descriptors, TILE=TILE, num_warps=8)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (values,) = data.inputs
    x = hold(np.floor(values).astype(np.int32).reshape(-1), "cuda")
    data.check(to_numpy(bench(copy)(x)).astype(np.float64))
