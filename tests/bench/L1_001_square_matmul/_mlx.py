"""KernelBench level 1, problem 1 in MLX: one matrix product on the GPU."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(to_numpy(bench(matmul)(hold(a), hold(b))))
