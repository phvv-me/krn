"""Correctness folder N4 in Triton: the approximate reciprocal square root by `tl.rsqrt`, which lowers through
libdevice's __nv_rsqrtf to PTX's `rsqrt.approx.ftz.f32` (the inputs, in [0.5, 1000], are normal, so the flush never
applies), which takes float32 only, so a half input is computed in float32 and stored back in its own type; checked
against the float64 reference within the folder's manifest tolerance. One element per lane and 1024
lanes per program, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0)."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def rsqrt_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    tl.store(y_ptr + offsets, tl.rsqrt(tl.load(x_ptr + offsets, mask=mask, other=1.0).to(tl.float32)), mask=mask)


def rsqrt(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    rsqrt_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(rsqrt)(hold(x, "cuda"))))
