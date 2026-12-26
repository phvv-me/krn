"""The reductions in MLX: the function `params.op` names, over axis 1 or over the whole vector."""

from functools import partial

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def reduce(x: mx.array, op: str, whole: bool = False, keepdims: bool = False) -> mx.array:
    out = mx.sum(x).reshape(1) if whole else getattr(mx, op)(x, axis=1, keepdims=keepdims)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(partial(reduce, **data.params))(hold(x))))
