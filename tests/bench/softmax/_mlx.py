"""The softmax and the log softmax of each row in MLX, the log as x less its log-sum-exp."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def softmax(x: mx.array) -> mx.array:
    out = mx.softmax(x, axis=1)
    mx.async_eval(out)
    return out


def log_softmax(x: mx.array) -> mx.array:
    out = x - mx.logsumexp(x, axis=1, keepdims=True)
    mx.async_eval(out)
    return out


FUNCTIONS = {"softmax": softmax, "log_softmax": log_softmax}


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(FUNCTIONS[data.params["function"]])(hold(x))))
