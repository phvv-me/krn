"""The grid of a narrow float type, for the tests of the types that compute by tables.

A `Grid` reads the values of a type from ml_dtypes, places a real number on them as a conversion rounds it, and
says what a function of `krn.math` should give for an operand: mpmath's value at 200 bits placed on the grid, with
NumPy's value for a special one and for the sign of a zero. It also runs the kernels of
tests/kernels/tabled_callers.py on a device.
"""

import math as host
from collections.abc import Callable, Sequence
from typing import ClassVar

import ml_dtypes
import mpmath
import numpy as np
from scipy import special

import krn

from ..kernels import tabled_callers as callers

EXACT: dict[str, Callable[..., mpmath.mpf]] = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": lambda x, y: x / y,
    "sqrt": mpmath.sqrt,
    "cbrt": lambda x: mpmath.sign(x) * mpmath.cbrt(abs(x)),
    "square": lambda x: x * x,
    "recip": lambda x: 1 / x,
    "rsqrt": lambda x: 1 / mpmath.sqrt(x),
    "exp": mpmath.exp,
    "exp2": lambda x: mpmath.power(2, x),
    "expm1": mpmath.expm1,
    "log": mpmath.log,
    "log2": lambda x: mpmath.log(x, 2),
    "log10": mpmath.log10,
    "log1p": mpmath.log1p,
    "sin": mpmath.sin,
    "cos": mpmath.cos,
    "tan": mpmath.tan,
    "asin": mpmath.asin,
    "acos": mpmath.acos,
    "atan": mpmath.atan,
    "sinh": mpmath.sinh,
    "cosh": mpmath.cosh,
    "tanh": mpmath.tanh,
    "asinh": mpmath.asinh,
    "acosh": mpmath.acosh,
    "atanh": mpmath.atanh,
    "erf": mpmath.erf,
    "erfc": mpmath.erfc,
    "expit": lambda x: 1 / (1 + mpmath.exp(-x)),
    "floor": mpmath.floor,
    "ceil": mpmath.ceil,
    "trunc": lambda x: mpmath.floor(x) if x >= 0 else mpmath.ceil(x),
    "rint": lambda x: mpmath.nint(x),
    "abs": abs,
    "fma": lambda x, y, z: x * y + z,
    "negative": lambda x: -x,
    "sign": mpmath.sign,
    "pow": mpmath.power,
    "atan2": mpmath.atan2,
    "hypot": mpmath.hypot,
    "copysign": lambda x, y: abs(x) if y >= 0 else -abs(x),
    "fmax": max,
    "fmin": min,
    "fmod": lambda x, y: mpmath.sign(x) * mpmath.fmod(abs(x), abs(y)),
    "exp10": lambda x: mpmath.power(10, x),
    "sigmoid": lambda x: 1 / (1 + mpmath.exp(-x)),
    "silu": lambda x: x / (1 + mpmath.exp(-x)),
    "gelu": lambda x: x / 2 * (1 + mpmath.erf(x / mpmath.sqrt(2))),
    "softplus": lambda x: mpmath.log1p(mpmath.exp(x)),
    "relu": lambda x: max(x, 0),
    "deg2rad": mpmath.radians,
    "radians": mpmath.radians,
    "rad2deg": mpmath.degrees,
    "degrees": mpmath.degrees,
    "nearbyint": mpmath.nint,
    "round": mpmath.nint,
    "float_power": mpmath.power,
    "remainder": lambda x, y: x - y * mpmath.nint(x / y),
    "fdim": lambda x, y: max(x - y, 0),
    "logaddexp": lambda x, y: mpmath.log(mpmath.exp(x) + mpmath.exp(y)),
    "logaddexp2": lambda x, y: mpmath.log(mpmath.power(2, x) + mpmath.power(2, y), 2),
    "gamma": mpmath.gamma,
    "gammaln": lambda x: mpmath.log(abs(mpmath.gamma(x))),
    "rgamma": mpmath.rgamma,
    "sinpi": mpmath.sinpi,
    "cospi": mpmath.cospi,
    "tanpi": lambda x: mpmath.sinpi(x) / mpmath.cospi(x),
    "sindg": lambda x: mpmath.sinpi(x / 180),
    "cosdg": lambda x: mpmath.cospi(x / 180),
    "tandg": lambda x: mpmath.sinpi(x / 180) / mpmath.cospi(x / 180),
    "cotdg": lambda x: mpmath.cospi(x / 180) / mpmath.sinpi(x / 180),
    "cosm1": lambda x: mpmath.cos(x) - 1,
    "sinc": mpmath.sincpi,
    "exprel": lambda x: mpmath.expm1(x) / x,
    "entr": lambda x: -x * mpmath.log(x),
    "logit": lambda p: mpmath.log(p / (1 - p)),
    "log_expit": lambda x: -mpmath.log1p(mpmath.exp(-x)),
    "rcbrt": lambda x: 1 / (mpmath.sign(x) * mpmath.cbrt(abs(x))),
    "ndtr": mpmath.ncdf,
}


def _turns(x: np.float64) -> np.float64:
    """sin(pi * x) in float64 with the exact zeros of a whole x, which take the sign of x, and a NaN at an infinity."""
    if not np.isfinite(x):
        return np.float64(np.nan)
    return np.copysign(0.0, x) if x == np.rint(x) else np.sin(np.pi * np.float64(host.remainder(x, 2.0)))


def _quarter_turns(x: np.float64) -> np.float64:
    """cos(pi * x) in float64 with the exact +0 of a half-whole x, and a NaN at an infinity."""
    if not np.isfinite(x):
        return np.float64(np.nan)
    return np.float64(0.0) if x - 0.5 == np.rint(x - 0.5) else np.cos(np.pi * np.float64(host.remainder(x, 2.0)))


def _pole_zero(x: np.float64) -> np.float64:
    """1 / gamma(x) in float64: a zero of the sign of x at a non-positive whole x, as the body of `rgamma` gives."""
    if np.isfinite(x) and x <= 0 and x == np.rint(x):
        return np.copysign(0.0, x)
    return np.float64(np.nan) if x == -np.inf else special.rgamma(x)


def _degrees(function: Callable[[np.float64], np.float64]) -> Callable[[np.float64], np.float64]:
    """A function of degrees that is a NaN at an infinity, where SciPy's gives a zero."""
    return lambda x: function(x) if np.isfinite(x) or x != x else np.float64(np.nan)


# NumPy's function of each name: the special values and the sign of a zero result, which mpmath does not keep, and
# the 6 comparisons
def _sign(x: np.float64) -> np.float64:
    """-1, 0 or 1 with the sign of x, a zero as it is: `krn.math.sign` keeps a signed zero, where NumPy gives +0."""
    return x if x == 0 else np.sign(x)


IEEE: dict[str, Callable[..., np.float64 | float]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "sqrt": np.sqrt, "cbrt": np.cbrt,
    "square": np.square, "recip": np.reciprocal, "rsqrt": lambda x: 1.0 / np.sqrt(x), "exp": np.exp, "exp2": np.exp2,
    "expm1": np.expm1, "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p, "sin": np.sin,
    "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "erf": lambda x: np.float64(host.erf(x)), "erfc": lambda x: np.float64(host.erfc(x)),
    "expit": lambda x: 1.0 / (1.0 + np.exp(-x)), "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc,
    "rint": np.rint, "abs": np.abs, "sign": _sign, "pow": np.power, "atan2": np.arctan2, "hypot": np.hypot,
    "copysign": np.copysign, "fmax": np.fmax, "fmin": np.fmin, "fmod": np.fmod, "negative": np.negative, "lt": np.less,
    "fma": lambda x, y, z: x * y + z,
    "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal,
    "exp10": lambda x: np.power(10.0, x), "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "silu": lambda x: x / (1.0 + np.exp(-x)), "softplus": lambda x: np.logaddexp(0.0, x),
    "gelu": lambda x: 0.5 * x * host.erfc(-x / host.sqrt(2.0)),  # minus infinity times a zero is a NaN, as in f32
    "relu": lambda x: np.maximum(x, 0.0), "deg2rad": np.deg2rad, "radians": np.deg2rad, "rad2deg": np.rad2deg,
    "degrees": np.rad2deg, "nearbyint": np.rint, "round": np.rint, "float_power": np.power,
    "remainder": lambda x, y: host.remainder(x, y) if y != 0 and np.isfinite(x) and y == y else np.nan,
    "fdim": lambda x, y: np.maximum(x - y, 0.0) if x == x and y == y else np.nan,
    "logaddexp": np.logaddexp, "logaddexp2": np.logaddexp2,
    "isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite,
    "gamma": special.gamma, "gammaln": lambda x: np.abs(special.gammaln(x)) if np.isinf(x) else special.gammaln(x),
    "rgamma": _pole_zero, "sinpi": _turns, "cospi": _quarter_turns, "tanpi": lambda x: _turns(x) / _quarter_turns(x),
    "sindg": _degrees(special.sindg), "cosdg": _degrees(special.cosdg), "tandg": _degrees(special.tandg),
    "cotdg": lambda x: _degrees(special.cosdg)(x) / _degrees(special.sindg)(x),
    "cosm1": lambda x: -2.0 * np.sin(x / 2.0) ** 2,
    "sinc": lambda x: np.float64(1.0) if x == 0 else _turns(x) / (np.pi * x),
    "exprel": special.exprel, "entr": special.entr, "logit": special.logit, "log_expit": special.log_expit,
    "rcbrt": lambda x: 1.0 / np.cbrt(x), "ndtr": special.ndtr,
}  # fmt: skip
# the functions that select one of their operands by the order of 2 of them: the test of the first 2 values
SELECTED: dict[str, Callable[[float, float], bool]] = {
    "replace_eq": lambda x, y: x == y, "replace_ne": lambda x, y: x != y, "replace_lt": lambda x, y: x < y,
    "replace_le": lambda x, y: x <= y, "replace_gt": lambda x, y: x > y, "replace_ge": lambda x, y: x >= y,
}  # fmt: skip
TESTED = ("isnan", "isinf", "isfinite", "signbit")  # the tests of one value, whose result is 0 or 1
KEPT = ("real", "conj", "conjugate")  # the functions of a complex value that leave a real one as it is


class Grid:
    """The values of a narrow float type by code, read from ml_dtypes, and the code a real number rounds to."""

    DTYPES: ClassVar[dict[str, type[np.generic]]] = {
        "f8e4m3fn": ml_dtypes.float8_e4m3fn,
        "f8e5m2": ml_dtypes.float8_e5m2,
        "f6e2m3": ml_dtypes.float6_e2m3fn,
        "f6e3m2": ml_dtypes.float6_e3m2fn,
        "f4e2m1": ml_dtypes.float4_e2m1fn,
        "f8e4m3fnuz": ml_dtypes.float8_e4m3fnuz,
        "f8e5m2fnuz": ml_dtypes.float8_e5m2fnuz,
    }
    # the types with a negative zero and NaN codes that carry a sign, whose operators the float32 route equals
    CONVERTED = tuple(label for label in DTYPES if not label.endswith("fnuz"))
    OPERATORS = ("add", "sub", "mul", "div")
    ORDERS = ("lt", "le", "gt", "ge", "eq", "ne")
    UNARY = (
        "sqrt", "cbrt", "square", "recip", "rsqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin",
        "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf", "erfc", "expit",
        "floor", "ceil", "trunc", "rint", "abs", "sign",
    )  # fmt: skip
    BINARY = ("pow", "atan2", "hypot", "copysign", "fmax", "fmin", "fmod")

    def __init__(self, label: str) -> None:
        self.label, self.dtype, self.bits = label, self.DTYPES[label], int(label[1])
        self.converted = label in self.CONVERTED
        decoded = np.arange(1 << self.bits, dtype=np.uint8).view(self.dtype).astype(np.float64)
        # the one NaN of an FNUZ type is the code of the sign bit alone, which gives it no sign to copy
        self.values = decoded if self.converted else np.where(np.isnan(decoded), np.nan, decoded)
        sizes = self.values[: 1 << (self.bits - 1)]
        self.largest = int(np.flatnonzero(np.isfinite(sizes)).max())
        self.sizes = [mpmath.mpf(float(size)) for size in sizes[: self.largest + 1]]
        self.sign = 1 << (self.bits - 1)
        # the NaN a result takes: the largest NaN code, the largest value where the type has none, and the code of
        # the sign bit alone in an FNUZ type
        held = int(np.flatnonzero(np.isnan(sizes)).max()) if np.isnan(sizes).any() else self.largest
        self.nan = held if self.converted else self.sign

    def codes(self) -> np.ndarray:
        """Every code of the type, as an array of its dtype and shape (2**bits,)."""
        return np.arange(1 << self.bits, dtype=np.uint8).view(self.dtype)

    def compared(self, first: np.ndarray, second: np.ndarray) -> list[np.ndarray]:
        """The 6 comparisons of `ORDERS` of 2 arrays of the dtype of the type and shape (n,), each bool of shape
        (n,), as their values compare."""
        with np.errstate(all="ignore"):
            wide = first.astype(np.float64), second.astype(np.float64)
            return [np.asarray(IEEE[name](*wide), np.bool_) for name in self.ORDERS]

    def drawn(self, seed: int, shape: tuple[int, ...]) -> np.ndarray:
        """Seeded codes of the type, as an array of its dtype and the shape `shape`."""
        return np.random.default_rng(seed).integers(0, 1 << self.bits, shape).astype(np.uint8).view(self.dtype)

    def expected(self, names: Sequence[str], *operands: np.ndarray) -> dict[str, list[int]]:
        """The code each function of `names` should give for each row of operands.

        operands: one array of the dtype of the type and shape (n,) an operand."""
        rows = list(zip(*[operand.view(np.uint8).tolist() for operand in operands], strict=True))
        return {name: [self.wanted(name, *row) for row in rows] for name in names}

    def functioned(self, device: krn.host.Device, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The results of `callers.functions` on a device.

        codes: the dtype of the type, shape (n,). The results are the functions of `UNARY`, shape (rows, n), and the
        negation, shape (n,), both of the dtype of the type."""
        out, negated = np.zeros((len(self.UNARY), codes.size), self.dtype), np.zeros(codes.size, self.dtype)
        callers.functions[device](codes, out, negated)
        return out, negated

    def operated(self, device: krn.host.Device, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
        """The results of `callers.operators` on a device, each of shape (rows, n).

        first, second: the dtype of the type, shape (n,). The 3 results are the 4 operators in the type, the same by
        float32, both of the dtype of the type, and the 6 comparisons as bool. A type no device converts leaves the
        second result zero."""
        out, by_float32 = np.zeros((4, first.size), self.dtype), np.zeros((4, first.size), self.dtype)
        order = np.zeros((6, first.size), np.bool_)
        if self.converted:
            callers.operators[device](first, second, out, by_float32, order)
        else:
            callers.in_type[device](first, second, out, order)
        return out, by_float32, order

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Every pair of codes of the type: 2 arrays of its dtype and shape (4**bits,)."""
        codes = self.codes()
        return np.repeat(codes, codes.size), np.tile(codes, codes.size)

    def placed(self, exact: mpmath.mpf, *, negative: bool) -> int:
        """The code of the value nearest the real number `exact`.

        A tie goes to the even code and a value past the range to the largest finite one; `negative` sets the sign
        bit."""
        size = abs(exact)
        below = max(code for code, held in enumerate(self.sizes) if held <= size)
        above = min(below + 1, self.largest)
        low, high = size - self.sizes[below], self.sizes[above] - size
        nearer = below if low < high or (low == high and below % 2 == 0) or below == self.largest else above
        signed = negative and (self.converted or nearer != 0)  # an FNUZ type has no negative zero
        return nearer | (self.sign if signed else 0)

    def selected(self, name: str, codes: Sequence[int]) -> int:
        """The code a function that selects, tests or keeps its operand gives: no value is computed."""
        values = [float(self.values[code]) for code in codes]
        if name in SELECTED:
            return codes[2] if SELECTED[name](values[0], values[1]) else codes[0]
        if name == "clip":
            return codes[1] if values[0] < values[1] else codes[2] if values[0] > values[2] else codes[0]
        if name == "signbit":
            return int(bool(codes[0] & self.sign)) if self.converted else int(values[0] < 0)
        return codes[0] if name in KEPT else int(bool(IEEE[name](np.float64(values[0]))))

    def takes(self, name: str) -> bool:
        """Whether the grid says what the function `name` should give."""
        named = (*TESTED, *KEPT, "clip", "imag", "copysign", "fabs", "absolute")
        return name in EXACT or name in SELECTED or name in named

    def wanted(self, name: str, *codes: int) -> int:
        """The code of the function or the operator `name` of operands given by their codes.

        The sign functions act on the sign bit of a code alone, so an infinity and a NaN keep their other bits, but
        in an FNUZ type, where they are functions of the value. A function that selects, tests or keeps an operand
        computes nothing (`selected`). Any other result is mpmath's value at 200 bits placed on the grid, with
        NumPy's value for a special one, for a zero, whose sign IEEE 754 gives, and for a function of a signed zero,
        which mpmath does not hold."""
        if name in SELECTED or name in (*TESTED, *KEPT, "clip"):
            return self.selected(name, codes)
        name = "abs" if name in ("fabs", "absolute") else name
        if name in ("abs", "copysign", "negative") and self.converted:
            cleared = codes[0] & ~self.sign
            return codes[0] ^ self.sign if name == "negative" else cleared | (codes[-1] & self.sign) * (name != "abs")
        operands = [float(self.values[code]) for code in codes]
        with np.errstate(all="ignore"):
            ieee = 0.0 if name == "imag" else float(IEEE[name](*[np.float64(operand) for operand in operands]))
        if ieee != ieee:
            return self.nan
        if not np.isfinite(ieee) or ieee == 0 or not np.isfinite(operands).all() or 0.0 in operands:
            return self.placed(mpmath.mpf(min(abs(ieee), float(self.sizes[-1]))), negative=bool(np.signbit(ieee)))
        with mpmath.workprec(200):
            exact = mpmath.re(EXACT[name](*[mpmath.mpf(operand) for operand in operands]))
            return self.placed(exact, negative=bool(np.signbit(ieee)))


def differing(got: np.ndarray, wants: list[int] | np.ndarray) -> list[int]:
    """The indices where the codes of 2 arrays differ.

    got: a narrow float dtype or uint8, shape (n,). wants: uint8 codes or a list of them, shape (n,)."""
    return np.flatnonzero(got.view(np.uint8) != np.asarray(wants, np.uint8)).tolist()


def scale_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Every pair of `e8m0` scales: 2 arrays of ml_dtypes' float8_e8m0fnu and shape (65536,)."""
    codes = np.arange(256, dtype=np.uint8)
    return np.repeat(codes, 256).view(ml_dtypes.float8_e8m0fnu), np.tile(codes, 256).view(ml_dtypes.float8_e8m0fnu)


def scale_wants(first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    """What 2 arrays of `e8m0` scales of shape (n,) should give: the codes of `* / + -`, uint8, and `<`, bool.

    A scale is 2**(code - 127), so a product adds 2 exponents and a quotient subtracts them. A sum of 2 equal scales
    is the next one, a sum of 2 neighbors is 1.5 of the larger, which rounds up, and any other sum is the larger. A
    difference of 2 neighbors is the smaller, and 0.75 of the larger rounds to it. A result past either end is held
    there, and a zero, a negative one and a NaN are the all-ones code."""
    x, y = first.view(np.uint8).astype(np.int64), second.view(np.uint8).astype(np.int64)
    nan = (x == 255) | (y == 255)
    held = {
        "product": x + y - 127,
        "quotient": x - y + 127,
        "total": np.maximum(x, y) + (np.abs(x - y) <= 1),
        "difference": np.where(x - y == 1, x - 1, x),
    }
    wants = {name: np.where(nan, 255, np.clip(code, 0, 254)).astype(np.uint8) for name, code in held.items()}
    wants["difference"][x <= y] = 255
    return wants | {"less": (x < y) & ~nan}


def scaled(device: krn.host.Device, first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    """The results of `callers.scales` on a device for 2 arrays of `e8m0` scales of shape (n,).

    They are keyed as `scale_wants` keys them: uint8 codes of shape (n,), and bool for `less`."""
    outs = {name: np.zeros(first.size, first.dtype) for name in ("product", "quotient", "total", "difference")}
    less = np.zeros(first.size, np.bool_)
    callers.scales[device](first, second, *outs.values(), less)
    return {name: out.view(np.uint8) for name, out in outs.items()} | {"less": less}
