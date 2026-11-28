"""Feature folder C2 in MLX: the int32 running sum along each row, which a GPU computes as blocks that hand their totals
on, one library call here."""

import mlx.core as mx
import numpy as np
from kbench import setup


def scan_blocks(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    x = mx.array(np.floor(values).astype(np.int32))
    data.check(np.array(bench(scan_blocks)(x)).reshape(-1).astype(np.float64))
