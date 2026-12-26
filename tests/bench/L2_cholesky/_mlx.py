"""MLX factors on the CPU alone, so this version runs there on every machine."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy

from . import common


def factor(a: mx.array) -> mx.array:
    out = mx.linalg.cholesky(a, stream=mx.cpu)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    common.check(data, to_numpy(bench(factor)(hold(common.matrix(*data.inputs)))))
