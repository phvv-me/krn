"""The function folders E1 and E2: each function computed in float64 by NumPy or SciPy."""

import numpy as np
import scipy.special

from tests.bench.common.py.elementwise import prepare as prepare

FUNCTIONS = {
    "acos": np.arccos,
    "asin": np.arcsin,
    "atan": np.arctan,
    "cos": np.cos,
    "cosh": np.cosh,
    "erf": scipy.special.erf,
    "exp": np.exp,
    "exp2": np.exp2,
    "expm1": np.expm1,
    "floor": np.floor,
    "log": np.log,
    "log1p": np.log1p,
    "log2": np.log2,
    "sin": np.sin,
    "sinh": np.sinh,
    "sqrt": np.sqrt,
    "tan": np.tan,
    "digamma": scipy.special.digamma,
    "erfc": scipy.special.erfc,
    "erfinv": scipy.special.erfinv,
    "expit": scipy.special.expit,
    "gamma": scipy.special.gamma,
    "gammaln": scipy.special.gammaln,
    "i0": scipy.special.i0,
    "i0e": scipy.special.i0e,
    "i1": scipy.special.i1,
    "j0": scipy.special.j0,
    "j1": scipy.special.j1,
    "ndtr": scipy.special.ndtr,
}


def reference(x: np.ndarray, function: str) -> np.ndarray:
    return FUNCTIONS[function](x.astype(np.float64))
