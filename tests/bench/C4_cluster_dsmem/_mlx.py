"""Feature folder C4 in MLX: each pair of rows exchanged, as two blocks of a cluster swap through distributed shared
memory, here one reversed view of the pairs made contiguous, since MLX has no clusters."""

import mlx.core as mx
import numpy as np
from kbench import setup

from tests.bench.C4_cluster_dsmem.common import paired_words


def exchange(x: mx.array) -> mx.array:
    out = mx.contiguous(x.reshape(-1, 2, x.shape[1])[:, ::-1]).reshape(-1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    x = mx.array(paired_words(values))
    data.check(np.array(bench(exchange)(x))[: values.size].astype(np.float64))
