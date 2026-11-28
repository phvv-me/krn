"""KernelBench level 1, problem 24 in MLX: the log softmax of each row, x less its log-sum-exp."""

import mlx.core as mx
import numpy as np
from kbench import setup


def log_softmax_rows(x: mx.array) -> mx.array:
    out = x - mx.logsumexp(x, axis=1, keepdims=True)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(log_softmax_rows)(mx.array(x))))
