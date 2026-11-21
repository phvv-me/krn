"""Kernels that call one elementary function on each element, for tests/integration/test_math_elementary_types.py.

Each is generic over the type of its operands and over the type of its results, so one kernel serves an integer
operand, whose result is a float, as well as a float one.
"""

from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def exp_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def log_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log(x[i])


@kernel
def sqrt_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def sin_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sin(x[i])


@kernel
def cos_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cos(x[i])


@kernel
def exp2_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp2(x[i])


@kernel
def exp10_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i])


@kernel
def expm1_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.expm1(x[i])


@kernel
def log2_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log2(x[i])


@kernel
def log10_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log10(x[i])


@kernel
def log1p_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log1p(x[i])


@kernel
def tan_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tan(x[i])


@kernel
def tanh_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i])


@kernel
def asin_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asin(x[i])


@kernel
def acos_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acos(x[i])


@kernel
def atan_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atan(x[i])


@kernel
def sinh_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinh(x[i])


@kernel
def cosh_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cosh(x[i])


@kernel
def asinh_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asinh(x[i])


@kernel
def acosh_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acosh(x[i])


@kernel
def atanh_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atanh(x[i])


@kernel
def cbrt_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cbrt(x[i])


@kernel
def rsqrt_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rsqrt(x[i])


@kernel
def recip_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.recip(x[i])


@kernel
def erf_each[X: T.ℂ, R: T.ℂ](x: Vector[X], out: Vector[R]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erf(x[i])


EACH = {
    "exp": exp_each,
    "log": log_each,
    "sqrt": sqrt_each,
    "sin": sin_each,
    "cos": cos_each,
    "exp2": exp2_each,
    "exp10": exp10_each,
    "expm1": expm1_each,
    "log2": log2_each,
    "log10": log10_each,
    "log1p": log1p_each,
    "tan": tan_each,
    "tanh": tanh_each,
    "asin": asin_each,
    "acos": acos_each,
    "atan": atan_each,
    "sinh": sinh_each,
    "cosh": cosh_each,
    "asinh": asinh_each,
    "acosh": acosh_each,
    "atanh": atanh_each,
    "cbrt": cbrt_each,
    "rsqrt": rsqrt_each,
    "recip": recip_each,
    "erf": erf_each,
}
