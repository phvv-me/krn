"""Correctness folder C1 (segments) in Triton: the warp shuffles inside every sub-warp segment of 2, 4, 8, 16 and 32
lanes, from the PTX shfl.sync instructions through tl.inline_asm_elementwise (python/triton/language/core.py, revision
v3.9.0), since Triton has no warp shuffle of its own. A program is 128 lanes in 4 warps, one thread a lane (the 1-D
blocked layout of 32 * num_warps elements puts element i on thread i), on the flat grid of the vector-add tutorial
(python/tutorials/01-vector-add.py). Each width's segment is the c operand of shfl.sync, ((32 - width) << 8) | clamp,
as CUDA's __shfl_*_sync(..., width) encode it: shfl.sync.idx reads lane v & 31 of the segment, shfl.sync.up and
shfl.sync.down shift within it. shfl.sync.bfly lets a mask of width or more read an earlier segment, which the folder
counts as outside, so a mask that leaves the segment keeps the thread's own value."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

LANES = 128
COLUMNS = 485  # per width: the source read, 32 xor masks, 32 up deltas and 32 down deltas


@triton.jit
def shfl_idx(value, lane, segment):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, $3, 0xffffffff;", "=r,r,r,r", [value, lane, segment], tl.int32, False, 1
    )


@triton.jit
def shfl_bfly(value, mask, segment):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, $3, 0xffffffff;", "=r,r,r,r", [value, mask, segment], tl.int32, False, 1
    )


@triton.jit
def shfl_up(value, delta, segment):
    return tl.inline_asm_elementwise(
        "shfl.sync.up.b32 $0, $1, $2, $3, 0xffffffff;", "=r,r,r,r", [value, delta, segment], tl.int32, False, 1
    )


@triton.jit
def shfl_down(value, delta, segment):
    return tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, $2, $3, 0xffffffff;", "=r,r,r,r", [value, delta, segment], tl.int32, False, 1
    )


@triton.jit
def shuffles_kernel(out_ptr, x_ptr, LANES: tl.constexpr, COLUMNS: tl.constexpr):
    i = tl.program_id(0) * LANES + tl.arange(0, LANES)
    v = tl.load(x_ptr + i)
    for group in tl.static_range(5):
        width = 2 << group
        row = out_ptr + i * COLUMNS + group * 97
        clamped = tl.full([LANES], ((32 - width) << 8) | (width - 1), tl.int32)
        open_below = tl.full([LANES], (32 - width) << 8, tl.int32)
        tl.store(row, shfl_idx(v, v & 31, clamped))
        for m in range(32):
            step = tl.full([LANES], m, tl.int32)
            tl.store(row + 1 + m, tl.where(m < width, shfl_bfly(v, step, clamped), v))
            tl.store(row + 33 + m, shfl_up(v, step, open_below))
            tl.store(row + 65 + m, shfl_down(v, step, clamped))


def shuffles(values: torch.Tensor) -> torch.Tensor:
    threads = values.numel()
    out = torch.empty((threads, COLUMNS), dtype=torch.int32, device=values.device)
    shuffles_kernel[(threads // LANES,)](out, values, LANES=LANES, COLUMNS=COLUMNS, num_warps=LANES // 32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(shuffles)(hold(codes.astype(np.int32), "cuda"))).astype(np.float64))
