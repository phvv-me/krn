"""KernelBench level 1, problem 16 in MLX: C = A.T @ B, with the transpose a view over A's storage."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a.T @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(to_numpy(bench(matmul)(hold(a), hold(b))))
