"""Feature folder N2 (rounding) in MLX: floor, ceil, trunc, round to nearest even and round half away of each float16
value widened to float32. MLX has no trunc or round half away, so trunc is ceil below zero and floor above, and away
is floor(|x| + 1/2) with the sign of x, exact since |x| + 1/2 is exact in float32 for every float16 value."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _rounded(x: mx.array) -> mx.array:
    v = x.astype(mx.float32)
    negative = (v.view(mx.uint32) >> 31) == 1
    magnitude = mx.floor(mx.abs(v) + 0.5)
    away = mx.where(negative, -magnitude, magnitude)
    return mx.stack([mx.floor(v), mx.ceil(v), mx.where(v < 0, mx.ceil(v), mx.floor(v)), mx.round(v), away], axis=1)


def rounded(x: mx.array) -> mx.array:
    out = _rounded(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(rounded)(mx.array(codes.astype(np.uint16)).view(mx.float16))))
