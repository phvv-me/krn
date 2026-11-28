"""GPU MODE problem 4 in Triton: the BT.601 luma 0.299 r + 0.587 g + 0.114 b of n pixels laid out as n rows of three
channels. One pixel per lane and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision v3.9.0) with three strided channel loads and the weighted sum."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def grayscale_kernel(gray_ptr, rgb_ptr, n_pixels, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_pixels
    pixel = rgb_ptr + 3 * offsets
    r = tl.load(pixel, mask=mask)
    g = tl.load(pixel + 1, mask=mask)
    b = tl.load(pixel + 2, mask=mask)
    tl.store(gray_ptr + offsets, 0.299 * r + 0.587 * g + 0.114 * b, mask=mask)


def grayscale(rgb: torch.Tensor) -> torch.Tensor:
    n = rgb.shape[0]
    gray = torch.empty(n, dtype=rgb.dtype, device=rgb.device)
    grayscale_kernel[(triton.cdiv(n, BLOCK),)](gray, rgb, n, BLOCK=BLOCK)
    return gray


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (rgb,) = data.inputs
    data.check(to_numpy(bench(grayscale)(hold(rgb, "cuda"))))
