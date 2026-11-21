"""What an elementary function of one real number should give in a float type, for
tests/integration/test_math_elementary_types.py.

The reference of every type is the same: mpmath's value at 200 bits, rounded once to the float type of the result
by comparing fractions (tests/helpers/exact_grid.py). NumPy in float64 gives only what has no finite nonzero value:
an infinity, a NaN, and a zero with its sign. An integer operand has the float of its own width as its result
type, `f16` for 8 bits, and is asked only with values that float holds.
"""

import math
from collections.abc import Callable

import ml_dtypes
import mpmath
import numpy as np

from krn.facts.targets import Feature
from krn.runtime.host import Device

from ..kernels.elementary_callers import EACH
from . import exact_grid, half_exact
from .exact_grid import Grid

EXACT: dict[str, Callable[[mpmath.mpf], mpmath.mpf]] = {
    "exp": mpmath.exp,
    "log": mpmath.log,
    "sqrt": mpmath.sqrt,
    "sin": mpmath.sin,
    "cos": mpmath.cos,
    "exp2": lambda x: mpmath.power(2, x),
    "exp10": lambda x: mpmath.power(10, x),
    "expm1": mpmath.expm1,
    "log2": lambda x: mpmath.log(x, 2),
    "log10": mpmath.log10,
    "log1p": mpmath.log1p,
    "tan": mpmath.tan,
    "tanh": mpmath.tanh,
    "asin": mpmath.asin,
    "acos": mpmath.acos,
    "atan": mpmath.atan,
    "sinh": mpmath.sinh,
    "cosh": mpmath.cosh,
    "asinh": mpmath.asinh,
    "acosh": mpmath.acosh,
    "atanh": mpmath.atanh,
    "cbrt": lambda x: mpmath.sign(x) * mpmath.cbrt(abs(x)),
    "rsqrt": lambda x: 1 / mpmath.sqrt(x),
    "recip": lambda x: 1 / x,
    "erf": mpmath.erf,
}
PLAIN: dict[str, Callable[[np.float64], np.float64]] = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "exp2": np.exp2,
    "exp10": lambda x: np.float64(np.power(10.0, x)),
    "expm1": np.expm1,
    "log2": np.log2,
    "log10": np.log10,
    "log1p": np.log1p,
    "tan": np.tan,
    "tanh": np.tanh,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "asinh": np.arcsinh,
    "acosh": np.arccosh,
    "atanh": np.arctanh,
    "cbrt": np.cbrt,
    "rsqrt": lambda x: np.float64(1.0 / np.sqrt(x)),
    "recip": lambda x: np.float64(1.0 / x),
    "erf": lambda x: np.float64(math.erf(x)),
}
# an integer type and the float a function of it computes in: the one of its width
FLOAT_OF: dict[type[np.integer], Grid] = {
    np.uint8: np.float16,
    np.int8: np.float16,
    np.uint16: np.float16,
    np.int16: np.float16,
    np.uint32: np.float32,
    np.int32: np.float32,
    np.uint64: np.float64,
    np.int64: np.float64,
}
# the integer type of the 2 parts of a fraction and the float a function of it computes in: f32 at least
FRACTION_OF: dict[type[np.integer], Grid] = {
    np.int8: np.float32,
    np.int16: np.float32,
    np.int32: np.float32,
    np.int64: np.float64,
}
WORDS = {np.float16: np.uint16, ml_dtypes.bfloat16: np.uint16, np.float32: np.uint32, np.float64: np.uint64}
FAR = 1 << 62  # the distance of a NaN from a number


def rounded(name: str, value: float, grid: Grid) -> np.floating:
    """The function `name` of the real `value`, exact and rounded once to nearest in the float type `grid`."""
    with np.errstate(all="ignore"), mpmath.workprec(200):
        plain = PLAIN[name](np.float64(value))
        if not np.isfinite(value) or not np.isfinite(plain) or plain == 0:
            return grid(plain)
        exact = EXACT[name](mpmath.mpf(float(value)))
        if grid is np.float64:
            return np.float64(float(exact))
        return exact_grid.nearest(half_exact._fraction(exact), grid)


def wanted(name: str, x: np.ndarray, grid: Grid) -> np.ndarray:
    """The function `name` of each element of `x`, any real dtype and shape (n,), as the dtype `grid`, shape (n,)."""
    return np.array([rounded(name, float(value), grid) for value in x.astype(np.float64)], dtype=grid)


def _line(values: np.ndarray) -> np.ndarray:
    """The codes of floats as Python integers along the number line: the size bits, negated below zero."""
    top = 1 << (8 * values.dtype.itemsize - 1)
    words = [int(word) for word in values.view(WORDS[values.dtype.type])]
    return np.array([-(word & (top - 1)) if word & top else word for word in words], dtype=object)


def places(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """How many codes of its float type each result lies from its wanted value.

    got, want: one float dtype, shape (n,). The answer is int64 of shape (n,): zero where both are NaN, `FAR` where
    one is."""
    lone = np.isnan(got.astype(np.float64)) ^ np.isnan(want.astype(np.float64))
    both = np.isnan(got.astype(np.float64)) & np.isnan(want.astype(np.float64))
    apart = np.minimum(np.abs(_line(got) - _line(want)), FAR).astype(np.int64)
    return np.where(both, 0, np.where(lone, FAR, apart))


def integers(kind: type[np.integer], seed: int, grid: Grid) -> np.ndarray:
    """Values of the integer type `kind` that the float type `grid` holds: every value of 8 bits, else the ends of
    the held range and seeded small values. The dtype `kind`, shape (n,)."""
    info = np.iinfo(kind)
    if info.bits == 8:
        return np.arange(info.min, info.max + 1).astype(kind)
    top = min(1 << (np.finfo(grid).nmant + 1), info.max)
    drawn = np.random.default_rng(seed).integers(max(info.min, -2000), 2000, 1500)
    return np.concatenate([[0, 1, 2, top, max(info.min, -top)], drawn]).astype(kind)


def reals(grid: Grid, seed: int) -> np.ndarray:
    """Seeded values of a float type with its special values in front: the dtype `grid`, shape (n,)."""
    rng = np.random.default_rng(seed)
    drawn = [rng.uniform(-20, 20, 3000), rng.uniform(0, 1e-3, 500), 10.0 ** rng.uniform(-30, 30, 500)]
    return np.concatenate([[0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan], *drawn]).astype(grid)


def fractions(part: type[np.integer], seed: int) -> np.ndarray:
    """Seeded fractions in lowest terms with a numerator of the integer type `part` and a denominator of its
    unsigned type, 4 chosen ones in front: a record of `num` and `den`, shape (n,)."""
    rng = np.random.default_rng(seed)
    num = np.concatenate([[0, 1, -3, 7], rng.integers(1, 100, 252)])
    den = np.concatenate([[1, 1, 2, 2], rng.integers(1, 100, 252)])
    shared = np.gcd(num, den)
    held = np.zeros(num.size, np.dtype([("num", part), ("den", f"uint{np.iinfo(part).bits}")]))
    held["num"], held["den"] = num // shared, den // shared
    return held


def computes(device: Device, grid: Grid) -> bool:
    """Whether a device computes in the float type `grid`: every one but a float64 where the target has none."""
    return grid is not np.float64 or device.target.has(Feature.FLOAT64)


def asked(device: Device, want: np.ndarray) -> np.ndarray:
    """Which results a device is asked for: all, but a subnormal one on a target that reads subnormals as zero.

    want: a float dtype, shape (n,). The answer is bool of shape (n,)."""
    size = np.abs(want.astype(np.float64))
    tiny = float(ml_dtypes.finfo(want.dtype).tiny) if device.target.denormal_flushes else 0.0
    return ~((size > 0) & (size < tiny))


def ran(device: Device, name: str, x: np.ndarray, grid: Grid) -> np.ndarray:
    """The function `name` of each element of `x` on a device: the dtype `grid`, shape (n,)."""
    out = np.zeros(x.size, grid)
    EACH[name][device](x, out)
    return out


def ordinary(values: np.ndarray) -> np.ndarray:
    """Which values are no subnormal of their float type: a device may read one as zero, so none is asked.

    values: a float dtype, shape (n,). The answer is bool of shape (n,)."""
    size = np.abs(values.astype(np.float64))
    return ~((size > 0) & (size < float(ml_dtypes.finfo(values.dtype).tiny)))


def missed(got: np.ndarray, want: np.ndarray, gate: float) -> np.ndarray:
    """Which results lie further than the relative error `gate` from their wanted value.

    got, want: one float dtype, shape (n,). A NaN is met by a NaN, and an infinity or a zero by itself. The answer is
    bool of shape (n,)."""
    found, exact = got.astype(np.float64), want.astype(np.float64)
    with np.errstate(invalid="ignore"):
        near = np.isfinite(found) & np.isfinite(exact) & (np.abs(found - exact) <= gate * np.abs(exact))
    return ~((np.isnan(found) & np.isnan(exact)) | (found == exact) | near)
