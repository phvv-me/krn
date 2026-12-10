"""KernelBench level 1, the reductions over dimension 1 in MLX: the function `params.op` names, over axis 1."""

from functools import partial

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def reduce(x: mx.array, op: str) -> mx.array:
    out = getattr(mx, op)(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(partial(reduce, **data.params))(hold(x))))
