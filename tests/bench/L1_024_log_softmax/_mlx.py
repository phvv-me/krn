"""KernelBench level 1, problem 24 in MLX: the log softmax of each row, x less its log-sum-exp."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def log_softmax_rows(x: mx.array) -> mx.array:
    out = x - mx.logsumexp(x, axis=1, keepdims=True)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(log_softmax_rows)(hold(x))))
