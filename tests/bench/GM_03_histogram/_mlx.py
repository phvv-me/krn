"""GPU MODE problem 3 in MLX: a 256-bin histogram of byte codes, a scatter add of ones into the bins (MLX has no
bincount)."""

import mlx.core as mx
import numpy as np
from kbench import setup

BINS = 256


def histogram(codes: mx.array) -> mx.array:
    bins = codes.astype(mx.int32)
    out = mx.zeros((BINS,), dtype=mx.int32).at[bins].add(mx.ones(bins.shape, dtype=mx.int32))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(histogram)(mx.array(codes))))
