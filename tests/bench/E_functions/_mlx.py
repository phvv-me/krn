"""The function folders E1 and E2 in MLX: each function MLX has as one call, queued with mx.async_eval."""

from functools import partial

import mlx.core as mx
import pytest
from kbench import setup
from kbench.mlx import hold, to_numpy

FUNCTIONS = {
    "acos": mx.arccos,
    "asin": mx.arcsin,
    "atan": mx.arctan,
    "cos": mx.cos,
    "cosh": mx.cosh,
    "erf": mx.erf,
    "exp": mx.exp,
    "exp2": lambda x: mx.power(mx.array(2.0, dtype=x.dtype), x),
    "expm1": mx.expm1,
    "floor": mx.floor,
    "log": mx.log,
    "log1p": mx.log1p,
    "log2": mx.log2,
    "sin": mx.sin,
    "sinh": mx.sinh,
    "sqrt": mx.sqrt,
    "tan": mx.tan,
    "erfinv": mx.erfinv,
    "expit": mx.sigmoid,
}


def apply(function: str, x: mx.array) -> mx.array:
    out = FUNCTIONS[function](x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    if (function := data.params["function"]) not in FUNCTIONS:
        pytest.skip(f"unsupported: mlx has no {function}")
    data.check(to_numpy(bench(partial(apply, function))(hold(x))))
