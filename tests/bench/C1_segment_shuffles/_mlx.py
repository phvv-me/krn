"""Feature folder C1 (segment shuffles) in MLX: the values each lane of a warp reads by index, xor, up and down shuffles
within segments of 2 to 32 lanes, computed as gathers of index arrays, since MLX has no warp shuffles: a source
outside the lane's segment leaves the lane its own value, as a shuffle does."""

import mlx.core as mx
import numpy as np
from kbench import setup

LANES = 32
WIDTHS = (2, 4, 8, 16, 32)


def shuffles(values: mx.array) -> mx.array:
    v = values.reshape(-1, LANES)
    warps = v.shape[0]
    lane = mx.arange(LANES)
    steps = mx.arange(LANES)[None, :]
    blocks = []
    for width in WIDTHS:
        base = (lane // width * width)[:, None]
        moved = mx.concatenate([lane[:, None] ^ steps, lane[:, None] - steps, lane[:, None] + steps], axis=1)
        fixed = mx.where((moved >= base) & (moved < base + width), moved, lane[:, None])
        source = base[None] + (v[:, :, None] & (LANES - 1)) % width
        blocks += [source, mx.broadcast_to(fixed, (warps, *fixed.shape))]
    warp_base = mx.arange(warps)[:, None, None] * LANES
    out = mx.take(values, mx.concatenate(blocks, axis=2) + warp_base).reshape(values.size, -1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(shuffles)(mx.array(codes.astype(np.int32)))).astype(np.float64))
