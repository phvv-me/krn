"""Functions of a float of 8 bits or fewer, as tables built when a kernel is captured.

A float of 4 bits has 16 codes and one of 8 bits has 256, so a function of such a value is a table of its result for
every code, and a function of 2 values a table of every pair. Each result is computed on the host in float64, where
the operands are exact, and rounded once to the type by the rule a conversion to it follows (`encode`): to nearest
with ties to even, the largest finite value past the range, and the type's NaN for a NaN, or its largest value where
it has none. So `x + y` in `f8e4m3fn` is the sum rounded to `f8e4m3fn`, in the type, with no float32 between: the
kernel reads one byte of a constant of the module (`krn._internals.nvvm.tables`). Float64 holds a sum, a product and
a square of 2 such values exactly, and a quotient, a root and the functions of libm within 2**-52, which cannot move
a value across the middle of 2 neighbors of a grid this coarse; tests/integration/test_tabled_types.py holds every
entry to exact fractions and to mpmath.

`c8`, the complex value of 2 `f4e2m1` parts in one byte with the real one in the low 4 bits, has 256 codes too: its
operators and functions are tables of every byte, each part rounded as an `f4e2m1` is. A quotient is formed in exact
fractions, since a float64 complex division rounds more than once.

The FNUZ floats have tables too, and a function with no table computes through float32. They have no
negative zero and one NaN, the code of the sign bit alone, so their sign functions are functions of the value. The
block scale e8m0, an unsigned power of two, has tables as well, so 2 scales multiply and divide in their own type:
a result rounds to the power of two that a conversion gives it, up from 1.5 of the one below, a positive result
past either end is held there, and a zero, a negative result and a NaN are the all-ones code.
"""

import cmath
import math
from bisect import bisect_right
from collections.abc import Callable
from fractions import Fraction
from functools import cache, partial

import numpy as np

from krn.quantization import E2M1, E2M3, E3M2, E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ, E8M0, FloatFormat, Special

from .dtypes import Dtype, complex_of, fp
from .host_values import SPECIAL
from .ir import TABLE_PREFIX

TABLED: dict[Dtype, FloatFormat] = {
    fp(4, 3): E4M3FN, fp(5, 2): E5M2, fp(2, 3): E2M3, fp(3, 2): E3M2, fp(2, 1): E2M1,
    fp(4, 3, fnuz=True): E4M3FNUZ, fp(5, 2, fnuz=True): E5M2FNUZ, fp(8, 0, signed=False): E8M0,
    fp(3, 4): FloatFormat(3, 4),
}  # fmt: skip


def _expit(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _erf(x: float) -> float:
    return math.erf(x)


def _erfc(x: float) -> float:
    return math.erfc(x)


def _gelu(x: float) -> float:
    """x times the standard normal distribution at x, the exact Gaussian form.

    The distribution is half the complementary error function of -x / sqrt(2), which keeps its digits far below
    zero, where 1 + erf cancels to nothing: a `bf16` holds the result there. Minus infinity times the zero of the
    distribution is a NaN, as the float bodies of `gelu` and the libraries give."""
    return 0.5 * x * math.erfc(-x / math.sqrt(2.0))


def _remainder(x: float, y: float) -> float:
    """The IEEE remainder, which NumPy's `remainder` is not: a zero divisor or an infinite x is a NaN."""
    return math.remainder(x, y) if y != 0 and math.isfinite(x) and y == y else math.nan


def _sign(x: float) -> float:
    """-1, 0 or 1 with the sign of x, a zero as it is: `krn.math.sign` keeps a signed zero, where NumPy gives +0."""
    return x if x == 0 else float(np.sign(x))


# the function of one value, by its name in `krn.math`, over float64
UNARY: dict[str, Callable[[float], float]] = {
    "sqrt": np.sqrt, "cbrt": np.cbrt,
    "square": np.square, "recip": np.reciprocal, "rsqrt": lambda x: 1.0 / np.sqrt(x), "sign": _sign,
    "exp": np.exp, "exp2": np.exp2, "exp10": lambda x: np.power(10.0, x), "expm1": np.expm1,
    "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc, "rint": np.rint, "nearbyint": np.rint, "round": np.rint,
    "erf": _erf, "erfc": _erfc, "expit": _expit, "sigmoid": _expit, "relu": lambda x: np.maximum(x, 0.0),
    "softplus": lambda x: np.logaddexp(0.0, x), "silu": lambda x: x * _expit(x), "gelu": _gelu,
    "deg2rad": np.deg2rad, "rad2deg": np.rad2deg, "radians": np.deg2rad, "degrees": np.rad2deg,
    **SPECIAL,
}  # fmt: skip
# the function of 2 values
BINARY: dict[str, Callable[[float, float], float]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "pow": np.power,
    "float_power": np.power, "atan2": np.arctan2, "hypot": np.hypot,
    "fmax": np.fmax, "fmin": np.fmin, "fmod": np.fmod, "remainder": _remainder,
    "fdim": lambda x, y: np.maximum(x - y, 0.0) if x == x and y == y else math.nan,
    "logaddexp": np.logaddexp, "logaddexp2": np.logaddexp2,
}  # fmt: skip
# the function of 3 values, tabled for a type of 6 bits or fewer: 262,144 triples at most, where a type of 8 bits
# has 16,777,216. Float64 holds the product and the sum of 3 such values exactly, so the result rounds once
TERNARY: dict[str, Callable[[float, float, float], float]] = {"fma": lambda x, y, z: x * y + z}
TERNARY_BITS = 6
# the functions whose bodies only compare and select: they run as they are written, on the tables of the comparisons
SELECTING = frozenset(
    {"clip", "where", "replace_eq", "replace_ne", "replace_lt", "replace_le", "replace_gt", "replace_ge"}
)
KEPT = frozenset({"real", "conj", "conjugate"})  # the functions of a complex value that keep a real one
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


# the complex types whose 2 parts share one byte, each with the format of a part
COMPLEX: dict[Dtype, FloatFormat] = {complex_of(fp(2, 1)): E2M1}
# the complex types of 2 parts of a byte each: too many codes for a table of pairs, so only a function of one value
# is tabled, by the 2 codes of its operand, and the operators are rows on the parts (`krn.math.stored_rows`)
PAIRS: dict[Dtype, FloatFormat] = {complex_of(fp(4, 3)): E4M3FN}


def _quotient(x: complex, y: complex) -> complex:
    """x / y of 2 complex values with finite parts and a nonzero y, each part the float64 nearest the exact one."""
    a, b, c, d = (Fraction(part) for part in (x.real, x.imag, y.real, y.imag))
    size = c * c + d * d
    real, imag = float((a * c + b * d) / size), float((b * c - a * d) / size)
    # a zero part takes the sign that IEEE 754 arithmetic of the parts gives it
    return complex(real or math.copysign(0.0, x.real * y.real), imag or math.copysign(0.0, x.imag * y.real))


def _divided(x: complex, y: complex) -> complex:
    return _quotient(x, y) if y != 0 else complex(np.complex128(x) / np.complex128(y))


def _signed(exact: Callable[[complex], complex], host: Callable[[complex], complex], z: complex) -> complex:
    """A function of a complex value with the sign C99 gives each zero part, as `exp(x - 0j)` is `e**x - 0j`.

    exact: the standard library's function, which keeps those signs and raises past the range of a float64.
    host: NumPy's, which returns the infinity or the NaN there, and which loses the sign of a zero part of an
        exponential or a sine: it is asked above the real axis, and a value below is the conjugate of its mirror,
        which holds for each function tabled."""
    try:
        return exact(z)
    except OverflowError, ValueError:
        above = complex(host(np.complex128(complex(z.real, abs(z.imag)))))
        return above.conjugate() if math.copysign(1.0, z.imag) < 0 else above


# the function of one complex value, of 2, and the tests of 2
COMPLEX_UNARY: dict[str, Callable[[complex], complex]] = {
    "sqrt": partial(_signed, cmath.sqrt, np.sqrt),
    "exp": partial(_signed, cmath.exp, np.exp),
    "log": partial(_signed, cmath.log, np.log),
    "sin": partial(_signed, cmath.sin, np.sin),
    "cos": partial(_signed, cmath.cos, np.cos),
    "tan": partial(_signed, cmath.tan, np.tan),
    "sinh": partial(_signed, cmath.sinh, np.sinh),
    "cosh": partial(_signed, cmath.cosh, np.cosh),
    "tanh": partial(_signed, cmath.tanh, np.tanh),
    "square": np.square,
    "recip": lambda z: _divided(1.0 + 0.0j, z),
}
COMPLEX_BINARY: dict[str, Callable[[complex, complex], complex]] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": _divided,
}
COMPLEX_ORDERS: dict[str, Callable[[complex, complex], bool]] = {"eq": np.equal, "ne": np.not_equal}
# the functions of a complex value whose result is a real number, a float of the type of its parts
COMPLEX_REAL: dict[str, Callable[[complex], float]] = {"abs": np.abs, "absolute": np.abs}
# the functions of the sign bits of the 2 parts alone: bit 3 is the sign of the real part and bit 7 of the other
COMPLEX_SIGNS = {"negative": 0x88, "conj": 0x80, "conjugate": 0x80}


@cache
def complex_table(fmt: FloatFormat, name: str) -> bytes | None:
    """The table of the function or the test `name` over every byte of a complex value of 2 parts of `fmt`, or every
    pair of bytes with the first in the high bits; None where the function has no table."""
    codes, mask = range(1 << (2 * fmt.bits)), (1 << fmt.bits) - 1
    if (flipped := COMPLEX_SIGNS.get(name)) is not None:
        return bytes(code ^ flipped for code in codes)
    values = [np.complex128(complex(fmt.table[code & mask], fmt.table[code >> fmt.bits])) for code in codes]

    def joined(z: complex) -> int:
        return encode(fmt, float(np.real(z))) | encode(fmt, float(np.imag(z))) << fmt.bits

    with np.errstate(all="ignore"):
        if (unary := COMPLEX_UNARY.get(name)) is not None:
            return bytes(joined(unary(values[a])) for a in codes)
        if (real := COMPLEX_REAL.get(name)) is not None:
            return bytes(encode(fmt, float(real(values[a]))) for a in codes)
        if (binary := COMPLEX_BINARY.get(name)) is not None:
            return bytes(joined(binary(values[a], values[b])) for a in codes for b in codes)
        if (order := COMPLEX_ORDERS.get(name)) is not None:
            return bytes(int(order(values[a], values[b])) for a in codes for b in codes)
    return None


@cache
def part_tables(fmt: FloatFormat, name: str) -> tuple[bytes, bytes] | None:
    """The 2 tables of the function `name` of one complex value of 2 parts of `fmt`, or None where it has none.

    The first holds the code of the real part of the result and the second that of the imaginary part, each for
    every pair of codes of the operand, with the code of its real part in the high bits."""
    if (unary := COMPLEX_UNARY.get(name)) is None:
        return None
    values, codes = fmt.table, range(1 << fmt.bits)
    with np.errstate(all="ignore"):
        results = [unary(np.complex128(complex(values[a], values[b]))) for a in codes for b in codes]
    reals = bytes(encode(fmt, float(np.real(result))) for result in results)
    return reals, bytes(encode(fmt, float(np.imag(result))) for result in results)


def encode(fmt: FloatFormat, value: float) -> int:
    """The code of the float of `fmt` nearest `value`, a tie to the even code.

    A value past the range, or an infinity, is the largest finite value. A NaN is the largest NaN code, the largest
    value where the format has none, and the code of the sign bit alone in an FNUZ format. Every other code takes
    the sign of `value`, a zero included, except that an FNUZ format has no negative zero."""
    if fmt.special is Special.FNU:
        return _scale_code(fmt, value)
    sizes = fmt.table[: 1 << (fmt.bits - 1)]
    largest = max(code for code, size in enumerate(sizes) if math.isfinite(size))
    sign, fnuz = 1 << (fmt.bits - 1), fmt.special is Special.FNUZ
    if value != value:
        return sign if fnuz else max((code for code, size in enumerate(sizes) if size != size), default=largest)
    size = abs(float(value))
    below = min(bisect_right(sizes, size, 0, largest + 1) - 1, largest)
    above = min(below + 1, largest)
    low, high = size - sizes[below], sizes[above] - size
    code = below if low < high or (low == high and below % 2 == 0) or size >= sizes[largest] else above
    negative = math.copysign(1.0, value) < 0 and not (fnuz and code == 0)
    return code | sign if negative else code


def _scale_code(fmt: FloatFormat, value: float) -> int:
    """The code of the unsigned power of two of `fmt` that `value` rounds to.

    The exponent rounds up from 1.5 of its power of two, as the conversion of the format does. A positive value past
    either end is held at that end, an infinity at the largest, and a zero, a negative value and a NaN have no
    code, so they are the all-ones one."""
    top = (1 << fmt.bits) - 1
    if not value > 0:
        return top
    if math.isinf(value):
        return top - 1
    mantissa, exponent = math.frexp(value)
    return min(max(exponent - 1 + fmt.exp_bias + (mantissa >= 0.75), 0), top - 1)


def _signs_of_values(fmt: FloatFormat, name: str) -> bytes:
    """The table of a sign function of a format with no sign bit to act on: a function of the value.

    An FNUZ format has its sign bit alone as its NaN, and an unsigned scale has no sign bit at all."""
    values, codes = fmt.table, range(1 << fmt.bits)
    if name == "copysign":
        return bytes(encode(fmt, math.copysign(values[a], values[b])) for a in codes for b in codes)
    if name == "signbit":
        return bytes(int(values[a] < 0) for a in codes)
    return bytes(encode(fmt, -values[a] if name == "negative" else abs(values[a])) for a in codes)


@cache
def table(fmt: FloatFormat, name: str) -> bytes | None:
    """The table of the function or the test `name` over every code of `fmt`, or None where it has none.

    A function of 2 values is tabled over every pair of codes and one of 3 over every triple, the first operand in
    the high bits. A value is the code of the result, and a test is 0 or 1."""
    codes = range(1 << fmt.bits)
    if name in KEPT:  # a real value is its own real part and its own conjugate, bit for bit
        return bytes(codes)
    if name == "imag":
        return bytes([encode(fmt, 0.0)] * len(codes))
    if name in SIGNS and fmt.special in (Special.FNUZ, Special.FNU):
        return _signs_of_values(fmt, name)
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
        if (ternary := TERNARY.get(name)) is not None and fmt.bits <= TERNARY_BITS:
            triples = ((values[a], values[b], values[c]) for a in codes for b in codes for c in codes)
            return bytes(encode(fmt, ternary(x, y, z)) for x, y, z in triples)
    return None


def intrinsic(bits: int, data: bytes) -> str:
    """The name of the intrinsic that reads `data` by the codes of its operands, each of `bits` bits."""
    return f"{TABLE_PREFIX}{bits}.{data.hex()}"
