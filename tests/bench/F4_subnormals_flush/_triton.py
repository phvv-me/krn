"""Correctness folder F4 in Triton: every float32 subnormal of both signs, copied and multiplied by two (the multiplier
of the krn version, which a multiply by one would let a compiler fold away). One pattern of each sign per lane and 1024
lanes per program, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0); each lane writes its row of four columns."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def scale_kernel(out_ptr, positive_ptr, negative_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    positive = tl.load(positive_ptr + offsets, mask=mask)
    negative = tl.load(negative_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 4
    tl.store(row, positive, mask=mask)
    tl.store(row + 1, positive * 2.0, mask=mask)
    tl.store(row + 2, negative, mask=mask)
    tl.store(row + 3, negative * 2.0, mask=mask)


def scale(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    n = positive.numel()
    out = torch.empty((n, 4), dtype=torch.float32, device=positive.device)
    scale_kernel[(triton.cdiv(n, BLOCK),)](out, positive, negative, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    positive, negative = (hold(codes.view(np.float32), "cuda") for codes in data.inputs)
    data.check(to_numpy(bench(scale)(positive, negative)))
