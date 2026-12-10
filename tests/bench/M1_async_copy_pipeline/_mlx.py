"""MLX floors the floating input and sums its eight-column tiles on the device."""

import mlx.core as mx
import numpy as np
from kbench import setup


def row_sums(a: mx.array) -> mx.array:
    out = mx.sum(mx.floor(a).astype(mx.int32).reshape(a.shape[0], -1, 8), axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    a = mx.array(values)
    mx.eval(a)
    data.check(np.array(bench(row_sums)(a)).reshape(-1).astype(np.float64))
