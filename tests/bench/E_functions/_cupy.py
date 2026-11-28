"""The function folders E1 and E2 in CuPy: each function, with the stream synchronized before the result is
returned."""

from functools import partial

import cupy as cp
import cupyx.scipy.special
import pytest
from kbench import setup

FUNCTIONS = {
    "acos": cp.arccos,
    "asin": cp.arcsin,
    "atan": cp.arctan,
    "cos": cp.cos,
    "cosh": cp.cosh,
    "erf": cupyx.scipy.special.erf,
    "exp": cp.exp,
    "exp2": cp.exp2,
    "expm1": cp.expm1,
    "floor": cp.floor,
    "log": cp.log,
    "log1p": cp.log1p,
    "log2": cp.log2,
    "sin": cp.sin,
    "sinh": cp.sinh,
    "sqrt": cp.sqrt,
    "tan": cp.tan,
    "digamma": cupyx.scipy.special.digamma,
    "erfc": cupyx.scipy.special.erfc,
    "erfinv": cupyx.scipy.special.erfinv,
    "expit": cupyx.scipy.special.expit,
    "gamma": cupyx.scipy.special.gamma,
    "gammaln": cupyx.scipy.special.gammaln,
    "i0": cupyx.scipy.special.i0,
    "i0e": cupyx.scipy.special.i0e,
    "i1": cupyx.scipy.special.i1,
    "j0": cupyx.scipy.special.j0,
    "j1": cupyx.scipy.special.j1,
    "ndtr": cupyx.scipy.special.ndtr,
}


def apply(function: str, x: cp.ndarray) -> cp.ndarray:
    y = FUNCTIONS[function](x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(partial(apply, data.params["function"]))(cp.asarray(x))))
