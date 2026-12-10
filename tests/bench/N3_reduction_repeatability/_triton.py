"""Correctness folder N3 in Triton: float32 row sums, one row per program as in the fused-softmax tutorial
(python/tutorials/02-fused-softmax.py, revision v3.9.0): the row loaded into a block of the next power of two columns,
masked, and reduced by `tl.sum`, within the float32 bound of common.py's float64 sums. `tl.sum` is a fixed reduction
tree for one compiled kernel, which stands in for krn's repeatable mode: the timed launch and two more must give the
same bits."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

LAUNCHES = 3


@triton.jit
def row_sums_kernel(out_ptr, x_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x_ptr + row * cols + offsets, mask=offsets < cols, other=0.0).to(tl.float32)
    tl.store(out_ptr + row, tl.sum(values, axis=0))


def row_sums(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty((rows, 1), dtype=x.dtype, device=x.device)
    row_sums_kernel[(rows,)](out, x, cols, BLOCK=triton.next_power_of_2(cols), num_warps=1)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    x = hold(data.inputs[0], "cuda")
    runs = [to_numpy(bench(row_sums)(x))] + [to_numpy(row_sums(x)) for _ in range(LAUNCHES - 1)]
    for run in runs[1:]:
        np.testing.assert_array_equal(run.view(np.uint8), runs[0].view(np.uint8), err_msg="repeated bits")
    data.check(runs[0])
