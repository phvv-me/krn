"""Feature folder M1 (copy pipeline) in MLX: the int32 sum of each row's tiles of 8, `mx.sum` over the tiles. MLX
exposes no copy pipeline, so its reduction stands in for the folder's staged tile loop. The integer parts are taken
on the host, as the krn version takes them."""

import mlx.core as mx
import numpy as np
from kbench import setup


def row_sums(a: mx.array) -> mx.array:
    out = mx.sum(a.reshape(a.shape[0], -1, 8), axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    a = mx.array(np.floor(values).astype(np.int32))
    data.check(np.array(bench(row_sums)(a)).reshape(-1).astype(np.float64))
