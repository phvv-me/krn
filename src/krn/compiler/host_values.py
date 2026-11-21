"""Float64 values of functions of one number that Python and NumPy compute well, for the tables of the narrow types.

A table of every code (`tabled`, `half_tables`) needs the value of its function at each value of the type, in
float64, near enough that one rounding to the type is the rounding of the exact value. The elementary functions are
NumPy's. The functions here are the others the standard library reaches: the gamma function and its logarithm, the
sines and cosines of turns and of degrees after an exact reduction of the argument, and a few closed forms written so
they keep their digits. Each follows the special values the function of its name has in `krn.math`.
"""

import math
from collections.abc import Callable

import numpy as np


def _is_pole(x: float) -> bool:
    """Whether x is a non-positive whole number, where the gamma function has a pole."""
    return x <= 0.0 and x == math.floor(x)


def _gamma(x: float) -> float:
    """gamma(x): an infinity of the sign of a zero, a NaN at a negative whole number and at minus infinity."""
    if x == 0.0:
        return math.copysign(math.inf, x)
    if x != x or x == math.inf:
        return x
    if x == -math.inf or _is_pole(x):
        return math.nan
    try:
        return math.gamma(x)
    except OverflowError:  # past 171.6 the value has no float64: it is an infinity in every narrower type too
        return math.inf


def _gammaln(x: float) -> float:
    """log(|gamma(x)|): an infinity at each pole and at either infinity."""
    if x != x:
        return x
    return math.inf if math.isinf(x) or _is_pole(x) else math.lgamma(x)


def _rgamma(x: float) -> float:
    """1 / gamma(x): a zero of the sign of x at each pole, and zero where gamma is past float64."""
    if x != x or x == -math.inf:
        return math.nan
    if _is_pole(x):
        return math.copysign(0.0, x)
    return float(np.float64(1.0) / np.float64(_gamma(x)))


def _turn(x: float) -> float:
    """The remainder of x by a whole turn of 2, folded into [-0.5, 0.5] so that sin(pi * it) is sin(pi * x): exact."""
    rest = math.remainder(x, 2.0)
    return math.copysign(1.0, rest) - rest if abs(rest) > 0.5 else rest


def _sinpi(x: float) -> float:
    """sin(pi x): the zero of a whole x has the sign of x."""
    if not math.isfinite(x):
        return math.nan
    return math.copysign(0.0, x) if x == math.floor(x) else math.sin(math.pi * _turn(x))


def _cospi(x: float) -> float:
    return math.sin(math.pi * (0.5 - abs(math.remainder(x, 2.0)))) if math.isfinite(x) else math.nan


def _tanpi(x: float) -> float:
    return float(np.float64(_sinpi(x)) / np.float64(_cospi(x)))


def _sindg(x: float) -> float:
    """The sine of x degrees: the remainder by 360 is exact, and it is folded into [-90, 90]."""
    if not math.isfinite(x):
        return math.nan
    rest = math.remainder(x, 360.0)
    return math.sin(math.radians(math.copysign(180.0, rest) - rest if abs(rest) > 90.0 else rest))


def _cosdg(x: float) -> float:
    return _sindg(90.0 - abs(math.remainder(x, 360.0))) if math.isfinite(x) else math.nan


def _sinc(x: float) -> float:
    """sin(pi x) / (pi x), one at zero."""
    return 1.0 if x == 0.0 else float(np.float64(_sinpi(x)) / np.float64(math.pi * x))


def _exprel(x: float) -> float:
    """(e**x - 1) / x: one at zero, an infinity at plus infinity."""
    if x == 0.0 or x == math.inf:
        return 1.0 if x == 0.0 else math.inf
    return float(np.expm1(x) / np.float64(x))


def _entr(x: float) -> float:
    """-x log(x) above zero, zero at zero, minus infinity below."""
    if x != x or x == 0.0:
        return x if x != x else 0.0
    return float(-x * np.log(x)) if x > 0.0 else -math.inf


def _logit(p: float) -> float:
    """log(p / (1 - p)) as a difference of 2 logarithms that keeps its digits; NaN outside [0, 1]."""
    return float(np.log(np.float64(p)) - np.log1p(np.float64(-p))) if 0.0 <= p <= 1.0 else math.nan


# the function of one value by its name in `krn.math`, over float64
SPECIAL: dict[str, Callable[[float], float]] = {
    "gamma": _gamma,
    "gammaln": _gammaln,
    "rgamma": _rgamma,
    "sinpi": _sinpi,
    "cospi": _cospi,
    "tanpi": _tanpi,
    "sindg": _sindg,
    "cosdg": _cosdg,
    "tandg": lambda x: float(np.float64(_sindg(x)) / np.float64(_cosdg(x))),
    "cotdg": lambda x: float(np.float64(_cosdg(x)) / np.float64(_sindg(x))),
    "cosm1": lambda x: -2.0 * np.sin(x / 2.0) ** 2,
    "sinc": _sinc,
    "exprel": _exprel,
    "entr": _entr,
    "logit": _logit,
    "log_expit": lambda x: -np.logaddexp(0.0, -x),
    "rcbrt": lambda x: 1.0 / np.cbrt(x),
    "ndtr": lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)),
}
