"""KernelBench level 1, problem 89 in MLX: the inclusive prefix sum along each row, one library call."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def cumsum(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(cumsum)(hold(x))))
