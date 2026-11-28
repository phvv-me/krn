"""Feature folder A1 in MLX: a 256-bin histogram of the low byte of each code, a scatter add of ones into the bins (MLX
has no atomics to call), returned as uint32, float16 and bfloat16 counts. The bfloat16 column is widened to float32
outside the timed call, since NumPy has no bfloat16."""

import mlx.core as mx
import numpy as np
from kbench import setup

BINS = 256


def histogram(codes: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    bins = codes.astype(mx.int32) & 0xFF
    counts = mx.zeros((BINS,), dtype=mx.int32).at[bins].add(mx.ones(bins.shape, dtype=mx.int32))
    out = counts.astype(mx.uint32), counts.astype(mx.float16), counts.astype(mx.bfloat16)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    columns = bench(histogram)(mx.array(codes))
    data.check(np.stack([np.array(column.astype(mx.float32)).astype(np.float64) for column in columns], axis=1))
