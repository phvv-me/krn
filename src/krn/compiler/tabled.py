"""Functions of a float of 8 bits or fewer, as tables built when a kernel is captured.

A float of 4 bits has 16 codes and one of 8 bits has 256, so a function of such a value is a table of its result for
every code, and a function of 2 values a table of every pair. Each result is computed on the host in float64, where
the operands are exact, and rounded once to the type by the rule a conversion to it follows (`encode`): to nearest
with ties to even, the largest finite value past the range, and the type's NaN for a NaN, or its largest value where
it has none. So `x + y` in `f8e4m3fn` is the sum rounded to `f8e4m3fn`, in the type, with no float32 between: the
kernel reads one byte of a constant of the module (`krn._internals.nvvm.tables`). Float64 holds a sum, a product and
a square of 2 such values exactly, and a quotient, a root and the functions of libm within 2**-52, which cannot move
a value across the middle of 2 neighbors of a grid this coarse; tests/integration/test_narrow_floats.py holds every
entry to exact fractions and to mpmath.

The FNUZ formats and e8m0 have no table: a conversion to them is not composed either (`krn.compiler.narrow`).
"""

import math
from bisect import bisect_right
from collections.abc import Callable
from functools import cache

import numpy as np

from krn.quantization import E2M1, E2M3, E3M2, E4M3FN, E5M2, FloatFormat

from .dtypes import Dtype, fp
from .ir import TABLE_PREFIX

TABLED: dict[Dtype, FloatFormat] = {fp(4, 3): E4M3FN, fp(5, 2): E5M2, fp(2, 3): E2M3, fp(3, 2): E3M2, fp(2, 1): E2M1}


def _expit(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _erf(x: float) -> float:
    return math.erf(x)


def _erfc(x: float) -> float:
    return math.erfc(x)


def _gelu(x: float) -> float:
    """x times the standard normal distribution at x, the exact Gaussian form."""
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))) if math.isfinite(x) else np.maximum(x, 0.0)


def _remainder(x: float, y: float) -> float:
    """The IEEE remainder, which NumPy's `remainder` is not: a zero divisor or an infinite x is a NaN."""
    return math.remainder(x, y) if y != 0 and math.isfinite(x) and y == y else math.nan


# the function of one value, by its name in `krn.math`, over float64
UNARY: dict[str, Callable[[float], float]] = {
    "sqrt": np.sqrt, "cbrt": np.cbrt,
    "square": np.square, "recip": np.reciprocal, "rsqrt": lambda x: 1.0 / np.sqrt(x), "sign": np.sign,
    "exp": np.exp, "exp2": np.exp2, "exp10": lambda x: np.power(10.0, x), "expm1": np.expm1,
    "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc, "rint": np.rint, "nearbyint": np.rint, "round": np.rint,
    "erf": _erf, "erfc": _erfc, "expit": _expit, "sigmoid": _expit, "relu": lambda x: np.maximum(x, 0.0),
    "softplus": lambda x: np.logaddexp(0.0, x), "silu": lambda x: x * _expit(x), "gelu": _gelu,
    "deg2rad": np.deg2rad, "rad2deg": np.rad2deg, "radians": np.deg2rad, "degrees": np.rad2deg,
}  # fmt: skip
# the function of 2 values
BINARY: dict[str, Callable[[float, float], float]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "pow": np.power,
    "float_power": np.power, "atan2": np.arctan2, "hypot": np.hypot,
    "fmax": np.fmax, "fmin": np.fmin, "fmod": np.fmod, "remainder": _remainder,
    "fdim": lambda x, y: np.maximum(x - y, 0.0) if x == x and y == y else math.nan,
    "logaddexp": np.logaddexp, "logaddexp2": np.logaddexp2,
}  # fmt: skip
# the test of one value, and of 2
TESTS: dict[str, Callable[[float], bool]] = {"isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite}
# the functions of the sign bit of a code alone, which IEEE 754 keeps off the value: an infinity and a NaN keep
# their other bits, where a function of the value would round them as a result. Each takes the mask of the sign.
SIGNS: dict[str, Callable[..., int]] = {
    "negative": lambda sign, a: a ^ sign,
    "abs": lambda sign, a: a & ~sign,
    "fabs": lambda sign, a: a & ~sign,
    "absolute": lambda sign, a: a & ~sign,
    "signbit": lambda sign, a: int(a & sign != 0),
    "copysign": lambda sign, a, b: (a & ~sign) | (b & sign),
}
ORDERS: dict[str, Callable[[float, float], bool]] = {
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
    "eq": np.equal,
    "ne": np.not_equal,
}


def encode(fmt: FloatFormat, value: float) -> int:
    """The code of the float of `fmt` nearest `value`, a tie to the even code: the largest finite value past the range
    or for an infinity, the largest NaN code for a NaN (the largest value where the format has none), and the sign of
    `value` on every other code, a zero included."""
    sizes = fmt.table[: 1 << (fmt.bits - 1)]
    largest = max(code for code, size in enumerate(sizes) if math.isfinite(size))
    if value != value:
        return max((code for code, size in enumerate(sizes) if size != size), default=largest)
    size = abs(float(value))
    below = min(bisect_right(sizes, size, 0, largest + 1) - 1, largest)
    above = min(below + 1, largest)
    low, high = size - sizes[below], sizes[above] - size
    code = below if low < high or (low == high and below % 2 == 0) or size >= sizes[largest] else above
    return code | (1 << (fmt.bits - 1)) if math.copysign(1.0, value) < 0 else code


@cache
def table(fmt: FloatFormat, name: str) -> bytes | None:
    """The table of the function or the test `name` over every code of `fmt`, or every pair of codes with the first in
    the high bits; None where the function has no table. A value is the code of the result, and a test is 0 or 1."""
    codes = range(1 << fmt.bits)
    if (signed := SIGNS.get(name)) is not None:
        sign = 1 << (fmt.bits - 1)
        if name == "copysign":
            return bytes(signed(sign, a, b) for a in codes for b in codes)
        return bytes(signed(sign, a) for a in codes)
    values = fmt.table
    with np.errstate(all="ignore"):
        if (unary := UNARY.get(name)) is not None:
            return bytes(encode(fmt, float(unary(np.float64(values[a])))) for a in codes)
        if (test := TESTS.get(name)) is not None:
            return bytes(int(test(np.float64(values[a]))) for a in codes)
        if (binary := BINARY.get(name)) is not None:
            pairs = ((np.float64(values[a]), np.float64(values[b])) for a in codes for b in codes)
            return bytes(encode(fmt, float(binary(x, y))) for x, y in pairs)
        if (order := ORDERS.get(name)) is not None:
            return bytes(int(order(values[a], values[b])) for a in codes for b in codes)
    return None


def intrinsic(fmt: FloatFormat, data: bytes) -> str:
    """The name of the intrinsic that reads `data` by the codes of its operands."""
    return f"{TABLE_PREFIX}{fmt.bits}.{data.hex()}"
