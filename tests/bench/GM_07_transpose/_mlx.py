"""GPU MODE problem 7 in MLX: the transpose of a matrix, materialized by `mx.contiguous` as torch's `.contiguous()`
does."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def transpose(x: mx.array) -> mx.array:
    out = mx.contiguous(x.T)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(transpose)(hold(x))))
