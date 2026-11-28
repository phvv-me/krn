"""Feature folder F1 (integers) in MLX: each 16-bit pattern read as int16, narrowed to int8 (its low byte) and rounded
to float16 (ties to even)."""

import mlx.core as mx
import numpy as np
from kbench import setup


def convert(codes: mx.array) -> tuple[mx.array, mx.array]:
    out = codes.astype(mx.int8), codes.astype(mx.float16)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    columns = bench(convert)(mx.array(codes.astype(np.uint16).view(np.int16)))
    data.check(np.stack([np.array(column).astype(np.float64) for column in columns], axis=1))
