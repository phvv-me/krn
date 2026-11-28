"""Feature folder F3 in MLX: the sign of each float16 pattern widened to float32, as copysign(1, x), its sign bit, x ==
0 and isnan. A NaN row's sign columns are NaN. MLX has no copysign or signbit, so the sign is the top bit of the
float32 word."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _signs(x: mx.array) -> mx.array:
    v = x.astype(mx.float32)
    nan = mx.isnan(v)
    negative = (v.view(mx.uint32) >> 31) == 1
    unit = mx.where(nan, mx.nan, mx.where(negative, -1.0, 1.0))
    sign = mx.where(nan, mx.nan, negative.astype(mx.float32))
    return mx.stack([unit, sign, (v == 0).astype(mx.float32), nan.astype(mx.float32)], axis=1)


def signs(x: mx.array) -> mx.array:
    out = _signs(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(signs)(mx.array(codes.astype(np.uint16)).view(mx.float16))))
