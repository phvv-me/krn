"""Correctness folder N3 in MLX: float32 row sums, `mx.sum`, which keeps one order for one shape: two further launches
must repeat the same bits, and the sums must lie within the float32 bound of common.py's float64 sums."""

import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.mlx import hold, to_numpy


def row_sums(x: mx.array) -> mx.array:
    out = mx.sum(x, axis=1, keepdims=True)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x = hold(data.inputs[0])
    sums = to_numpy(bench(row_sums)(x))
    again, once_more = (to_numpy(row_sums(x)).view(np.uint8) for _ in range(2))
    np.testing.assert_array_equal(again, once_more, err_msg="repeated bits of mx.sum")
    data.check(sums)
