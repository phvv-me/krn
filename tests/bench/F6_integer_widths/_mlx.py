"""Feature folder F6 in MLX: each code read as signed and unsigned integers of 8, 4 and 2 bits, the plain idiom MLX has
for sub-byte types: the low bits masked for the unsigned reading, and shifted to the top of an int32 and
arithmetically shifted back for the signed one."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _widths(codes: mx.array) -> mx.array:
    x = codes.astype(mx.int32)
    return mx.stack([(x << 24) >> 24, x, (x << 28) >> 28, x & 15, (x << 30) >> 30, x & 3], axis=1)


def widths(codes: mx.array) -> mx.array:
    out = _widths(codes)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(widths)(mx.array(codes))))
