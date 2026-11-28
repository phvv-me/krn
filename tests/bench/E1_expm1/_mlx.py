"""Elementary function folder E1 in MLX: expm1 by Kahan's form (e^x - 1) x / log(e^x), in one compiled kernel. MLX's own
`mx.expm1` (0.32.4) is off by up to 4.2e-5 relative on this folder's range (x near 20), far outside its 5e-7 tolerance,
while MLX's exp and log are accurate: the form's worst error over [-20, 20] is 3.6e-7."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _expm1(x: mx.array) -> mx.array:
    grown = mx.exp(x)
    less_one = grown - 1.0
    kahan = mx.where(less_one == -1.0, -1.0, less_one * x / mx.log(grown))
    return mx.where(grown == 1.0, x, mx.where(mx.isinf(grown), grown, kahan))


def expm1(x: mx.array) -> mx.array:
    out = _expm1(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(expm1)(mx.array(x))))
