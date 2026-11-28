"""The function folders E1 and E2 in krn: each function of krn.math through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each


@kernel
def exp(v):
    return math.exp(v, method="precise")


@kernel
def log(v):
    return math.log(v, method="precise")


FUNCTIONS = {
    "acos": math.acos,
    "asin": math.asin,
    "atan": math.atan,
    "cos": math.cos,
    "cosh": math.cosh,
    "erf": math.erf,
    "exp": exp,
    "exp2": math.exp2,
    "expm1": math.expm1,
    "floor": math.floor,
    "log": log,
    "log1p": math.log1p,
    "log2": math.log2,
    "sin": math.sin,
    "sinh": math.sinh,
    "sqrt": math.sqrt,
    "tan": math.tan,
    "digamma": math.digamma,
    "erfc": math.erfc,
    "erfinv": math.erfinv,
    "expit": math.expit,
    "gamma": math.gamma,
    "gammaln": math.gammaln,
    "i0": math.i0,
    "i0e": math.i0e,
    "i1": math.i1,
    "j0": math.j0,
    "j1": math.j1,
    "ndtr": math.ndtr,
}


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=FUNCTIONS[data.params["function"]], acc=T.f32)
    data.check(y.numpy())
