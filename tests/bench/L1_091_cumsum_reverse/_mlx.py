"""KernelBench level 1, problem 91 in MLX: the running sum along each row from its end, `mx.cumsum` reversed."""

import mlx.core as mx
import numpy as np
from kbench import setup


def cumsum_reverse(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1, reverse=True)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(cumsum_reverse)(mx.array(x))))
