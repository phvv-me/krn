"""Correctness folder M1 (async copy pipeline) in Triton: each program sums the 8-column tiles of 8 rows, looping over
the columns in 128-column steps with tl.range(..., num_stages=STAGES) (python/triton/language/core.py, revision
v3.9.0), Triton's software pipeline over the loop's loads, the k loop of python/tutorials/03-matrix-multiplication.py
with its num_stages. The 3-stage ring is timed and the 2-stage ring is checked too, as the krn version checks both
stage counts: the stage count must never change a sum. The integer parts are taken on the host, as the krn version
takes them."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

ROWS = 8
STEP = 128


@triton.jit
def row_sums_kernel(out_ptr, a_ptr, cols, ROWS: tl.constexpr, STEP: tl.constexpr, STAGES: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    steps = tl.arange(0, STEP)
    acc = tl.zeros([ROWS, 8], tl.int32)
    for start in tl.range(0, cols, STEP, num_stages=STAGES):
        tile = tl.load(a_ptr + rows[:, None] * cols + start + steps[None, :])
        acc += tl.sum(tl.reshape(tile, [ROWS, STEP // 8, 8]), axis=1)
    tl.store(out_ptr + rows[:, None] * 8 + tl.arange(0, 8)[None, :], acc)


def row_sums(a: torch.Tensor, stages: int) -> torch.Tensor:
    rows, cols = a.shape
    out = torch.empty((rows, 8), dtype=torch.int32, device=a.device)
    row_sums_kernel[(rows // ROWS,)](out, a, cols, ROWS=ROWS, STEP=STEP, STAGES=stages, num_warps=4)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (values,) = data.inputs
    a = hold(np.floor(values).astype(np.int32), "cuda")
    data.check(to_numpy(row_sums(a, 2)).reshape(-1).astype(np.float64))
    data.check(to_numpy(bench(row_sums)(a, 3)).reshape(-1).astype(np.float64))
