"""Feature folder F1 (dtypes) in MLX: each 16-bit pattern read as float16 widened to float32 and narrowed to bfloat16,
and read as bfloat16 widened to float32. The bfloat16 column is widened to float32 outside the timed call, since
NumPy has no bfloat16."""

import mlx.core as mx
import numpy as np
from kbench import setup


def convert(half: mx.array, brain: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    out = half.astype(mx.float32), half.astype(mx.bfloat16), brain.astype(mx.float32)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    patterns = mx.array(codes.astype(np.uint16))
    columns = bench(convert)(patterns.view(mx.float16), patterns.view(mx.bfloat16))
    data.check(np.stack([np.array(column.astype(mx.float32)).astype(np.float64) for column in columns], axis=1))
