"""KernelBench level 1, the reductions over dimension 1 in MLX: the function `params.op` names, over axis 1."""

from functools import partial

import mlx.core as mx
import numpy as np
from kbench import setup


def reduce(x: mx.array, op: str) -> mx.array:
    out = getattr(mx, op)(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(partial(reduce, **data.params))(mx.array(x))))
