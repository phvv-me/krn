"""Feature folder F5 (wrap) in MLX: the sum, difference and product of int8 pairs, which wrap in two's complement."""

import mlx.core as mx
import numpy as np
from kbench import setup


def wrap_ops(a: mx.array, b: mx.array) -> mx.array:
    out = mx.stack([a + b, a - b, a * b], axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (mx.array(np.ascontiguousarray(pairs[:, byte]).view(np.int8)) for byte in (1, 0))
    data.check(np.array(bench(wrap_ops)(a, b)))
