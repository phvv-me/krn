"""Conversions in MLX: each 16-bit pattern read as float16 widened to float32 and narrowed to bfloat16, and read as
bfloat16 widened to float32, or read as int16, narrowed to int8 (its low byte) and rounded to float16 (ties to even).
The columns are widened to float32 outside the timed call, since NumPy has no bfloat16."""

import mlx.core as mx
import numpy as np
from kbench import setup


def convert_floats(half: mx.array, brain: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    out = half.astype(mx.float32), half.astype(mx.bfloat16), brain.astype(mx.float32)
    mx.async_eval(out)
    return out


def convert_integers(codes: mx.array) -> tuple[mx.array, mx.array]:
    out = codes.astype(mx.int8), codes.astype(mx.float16)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    patterns = mx.array(codes.astype(np.uint16))
    if data.params["kind"] == "integers":
        columns = bench(convert_integers)(patterns.view(mx.int16))
    else:
        columns = bench(convert_floats)(patterns.view(mx.float16), patterns.view(mx.bfloat16))
    data.check(np.stack([np.array(column.astype(mx.float32)).astype(np.float64) for column in columns], axis=1))
