"""Correctness folder C1 (segments) in krn: the warp shuffles inside every sub-warp segment of 2, 4, 8, 16 and 32 lanes.

Each width is one call of `segment`, with its width a literal. A source read takes its lane from the thread's own data
(`v & 31`), which is a per-lane source; the xor masks, up deltas and down deltas are loop indices, the same on every
lane. A per-lane lane mask is not here: its wrong result on apple_m4 is the integration case
tests/integration/test_segment_lane_masks.py. Every thread's 485 results are checked against common.py.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import CaptureError

COLUMNS = 5 * 97  # per width: the source read, 32 xor masks, 32 up deltas and 32 down deltas


@kernel
def segment(v: T.i32, width: int, out: Vector[T.i32], base: T.u64) -> None:
    out[base] = warp.shfl(v, v & 31, width=width)
    for m in range(32):
        out[base + 1 + m] = warp.shfl_xor(v, m, width=width)
        out[base + 33 + m] = warp.shfl_up(v, m, width=width)
        out[base + 65 + m] = warp.shfl_down(v, m, width=width)


@kernel
def exchange(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    # kernels read no module names, so the 485 columns (97 per width, COLUMNS) and the 97 are written out here
    i = grid.thread_rank()
    v = x[i]
    row = i * 485
    segment(v, 2, out, row)
    segment(v, 4, out, row + 97)
    segment(v, 8, out, row + 194)
    segment(v, 16, out, row + 291)
    segment(v, 32, out, row + 388)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    x = krn.tensor(codes.astype(np.int32), device=device)
    out = krn.empty(codes.size * COLUMNS, dtype=T.i32, device=device)
    try:
        bench(exchange[device])(x, out, launch=Blocks(codes.size // 256, threads=256))
    except CaptureError as error:
        if device.target.warp_size != 1 or "width" not in str(error):
            raise
        raise NamedRefusal(
            f"unsupported on {device.target.arch}: krn refuses the segment width by name: {error}"
        ) from error
    data.check(out.numpy().reshape(codes.size, COLUMNS).astype(np.float64))
