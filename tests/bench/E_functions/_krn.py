"""The function folders E1 and E2 in krn: each function of krn.math through `each`, the maps' family kernel."""

from kbench import setup

from krn import T, Tile, kernel, math
from tests.bench.common.py.elementwise import check_each


@kernel
def exp[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return math.exp(v, method="precise")


@kernel
def log[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return math.log(v, method="precise")


@kernel
def log2[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return math.log2(v, method="precise")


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
    "log2": log2,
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
    check_each(data, bench, device, FUNCTIONS[data.params["function"]])
