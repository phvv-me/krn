"""GPU MODE problem 6 in Triton: the valid 1-D correlation out[i] = sum over k of x[i + k] w[k].

The flat elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision 58c0b9ae):
1024 outputs per program with int64 offsets and a mask, the taps unrolled with tl.static_range and each weight loaded
once per program as a scalar. The taps' loads overlap, so a block's 1024 inputs and its halo of k - 1 come from DRAM
once and the shifted reads hit L1; float32 arithmetic for every input type, stored back in the input's type."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def conv1d_kernel(out_ptr, x_ptr, w_ptr, n_out, TAPS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_out
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TAPS):
        acc += tl.load(x_ptr + offsets + k, mask=mask).to(tl.float32) * tl.load(w_ptr + k)
    tl.store(out_ptr + offsets, acc, mask=mask)


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.shape[0] < w.shape[0]:
        return x[:0]
    n_out = x.numel() - w.numel() + 1
    out = x.new_empty(n_out)
    conv1d_kernel[(triton.cdiv(n_out, BLOCK),)](out, x, w, n_out, TAPS=w.numel(), BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(conv1d)(hold(x, "cuda"), hold(w, "cuda"))))
