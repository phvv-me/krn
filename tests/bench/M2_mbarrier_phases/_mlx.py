"""Feature folder M2 in MLX: 2x + 1 of int32 values, two dependent elementwise steps, which stand in for the two phases
of the folder's barrier, since MLX has no mbarrier. The integer parts are taken on the host, as the krn version takes
them."""

import mlx.core as mx
import numpy as np
from kbench import setup


def two_phases(x: mx.array) -> mx.array:
    out = x * 2 + 1
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    x = mx.array(np.floor(values).astype(np.int32).reshape(-1))
    data.check(np.array(bench(two_phases)(x)).astype(np.float64))
