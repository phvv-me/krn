"""Correctness folder C1 (segments) in krn: the warp shuffles inside every sub-warp segment of 2, 4, 8, 16 and 32 lanes.

Each width is one call of `segment`, with its width a literal. A source read takes its lane from the thread's own data
(`v & 31`), which is a per-lane source; the xor masks, up deltas and down deltas are loop indices, the same on every
lane. A warp stages 97 results per lane for one width, writes them out together, then reuses the same 12,416 bytes
for the next width. Every thread's 485 results are checked against common.py.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, block, kernel, shared_array, warp
from krn import types as T
from krn.errors import CaptureError

COLUMNS = 5 * 97  # per width: the source read, 32 xor masks, 32 up deltas and 32 down deltas


@kernel
def segment(v: T.i32, width: int, stage: Vector[T.i32], out: Vector[T.i32], first: T.u64, column: T.u64) -> None:
    lane = T.u64(block.thread_rank())
    base = lane * 97
    stage[base] = warp.shfl(v, v & 31, width=width)
    block.sync()
    for m in range(32):
        stage[base + 1 + m] = warp.shfl_xor(v, m, width=width)
        block.sync()
        stage[base + 33 + m] = warp.shfl_up(v, m, width=width)
        block.sync()
        stage[base + 65 + m] = warp.shfl_down(v, m, width=width)
        block.sync()
    for k in range(97):
        at = T.u64(k) * 32 + lane
        out[(first + at // 97) * 485 + column + at % 97] = stage[at]
    block.sync()


@kernel
def exchange(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    stage = shared_array(T.i32, 32 * 97)
    first = T.u64(block.index().x) * 32
    v = x[first + T.u64(block.thread_rank())]
    segment(v, 2, stage, out, first, 0)
    segment(v, 4, stage, out, first, 97)
    segment(v, 8, stage, out, first, 194)
    segment(v, 16, stage, out, first, 291)
    segment(v, 32, stage, out, first, 388)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        x = krn.tensor(codes.astype(np.int32), device=device)
        out = krn.empty(codes.size * COLUMNS, dtype=T.i32, device=device)
        try:
            bench(exchange)(x, out, launch=Blocks(codes.size // 32, threads=32))
        except CaptureError as error:
            if device.target.warp_size != 1 or "width" not in str(error):
                raise
            raise NamedRefusal(
                f"unsupported on {device.target.arch}: krn refuses the segment width by name: {error}"
            ) from error
        data.check(out.numpy().reshape(codes.size, COLUMNS).astype(np.float64))
