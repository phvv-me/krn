"""Feature folder C1 (partial votes) in MLX: each warp's ballot, all and any over the lanes its mask keeps, as bit
arithmetic on its code in one compiled kernel, since MLX has no warp votes: the members are the upper half and the
code's bits, each lane's predicate is the code's bit at (lane + 5) mod 16, the code rotated right by 5 in each half.
Each warp's three answers repeat for its 32 lanes."""

import mlx.core as mx
import numpy as np
from kbench import setup

LANES = 32
UPPER = 0xFFFF0000  # lanes 16 to 31, members whatever the code


@mx.compile
def _votes(codes: mx.array) -> mx.array:
    member = codes | UPPER
    rotated = ((codes >> 5) | (codes << 11)) & 0xFFFF
    ballot = member & (rotated | (rotated << 16))
    rows = mx.stack([ballot, (ballot == member).astype(mx.uint32), (ballot != 0).astype(mx.uint32)], axis=1)
    return mx.broadcast_to(rows[:, None, :], (codes.shape[0], LANES, 3)).reshape(-1, 3)  # one copy, faster than repeat


def votes(codes: mx.array) -> mx.array:
    out = _votes(codes)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(votes)(mx.array(codes.astype(np.uint32)))).astype(np.float64))
