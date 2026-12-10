"""GPU MODE problem 2 in MLX: `mx.cumsum`."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def prefix_sum(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=0)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(prefix_sum)(hold(x))))
