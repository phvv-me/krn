"""The float64 rows of the directed functions of `krn.math`, and of the normal tail functions, whose argument needs the
float64 splitter of `normal._erfc_corrected`.

A sum, a product, a quotient, a root and a fused product are rounded toward minus infinity, toward plus infinity or
toward zero. Each row rounds to nearest, finds the sign of the exact value minus that result, and steps one float
toward the mode where the sign asks for it. The sign is exact: a sum's error is TwoSum's, and a product's, a quotient's
and a root's come from one fused multiply-add of operands scaled by powers of two (`frexp`, `ldexp`), so no part of
the residual underflows and a result that overflowed gives an infinite residual of the right sign. The step is
`nextafter`, which knows the grid at a subnormal, at a power of two and at the largest float. These rows need a fused
multiply-add, a `nextafter` and subnormals that are kept, which every target with a 64-bit float has; the float32 rows
of `directed.py` are written for targets that lack them. `krn.math` registers each row on its function.

Measured on the Mac's CPU against exact rational arithmetic on 18,456 operand sets a function, with every pairing of
the special values, results that overflow and underflow, and fused products that cancel: every result equal, sign of
zero included. One range of the fused product is not claimed exact: a rounded product plus `c` that reaches infinity
where the fused result is still the largest float.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from . import rounded
from .core._erfc_corrected import _erfc_corrected
from .core.log_ndtr import _log_ndtr
from .core.sqrt_composed import _sign_carrier
from .directed import _sum_error


@kernel
def _lowered[F: fp](nearest: F, residual: F) -> F:
    """The largest float not above the exact value.

    It is `nearest`, or the float below it when the exact value lies below (`residual` is negative) or `nearest`
    overflowed to plus infinity."""
    return math.nextafter(nearest, -math.inf) if residual < 0.0 or nearest == math.inf else nearest


@kernel
def _raised[F: fp](nearest: F, residual: F) -> F:
    """The smallest float not below the exact value, as `_lowered` is the largest not above it."""
    return math.nextafter(nearest, math.inf) if residual > 0.0 or nearest == -math.inf else nearest


@kernel
def _inward[F: fp](nearest: F, residual: F) -> F:
    """The float on the side of zero of the exact value.

    A zero `nearest` already has the sign of the exact value."""
    return _lowered(nearest, residual) if nearest > 0.0 else _raised(nearest, residual) if nearest < 0.0 else nearest


@kernel
def _product_residual[F: fp](a: F, b: F, product: F) -> F:
    """A float with the sign of the exact a * b minus `product`, for nonzero finite operands.

    Each operand is a fraction times a power of two, and the rounded product is scaled by the same powers, which is
    exact."""
    fraction_a, exponent_a = math.frexp(a)
    fraction_b, exponent_b = math.frexp(b)
    return math.fma(fraction_a, fraction_b, -math.ldexp(product, -(exponent_a + exponent_b)))


@kernel
def _quotient_residual[F: fp](a: F, b: F, quotient: F) -> F:
    """A float with the sign of the exact a / b minus `quotient`, for nonzero finite operands.

    It is the sign of a - quotient * b, turned when b is negative."""
    fraction_a, exponent_a = math.frexp(a)
    fraction_b, exponent_b = math.frexp(b)
    remainder = math.fma(-math.ldexp(quotient, exponent_b - exponent_a), fraction_b, fraction_a)
    return remainder if b > 0.0 else -remainder


@kernel
def _root_residual[F: fp](x: F, root: F) -> F:
    """A float with the sign of x minus the square of `root`, for a positive finite x.

    x is scaled by an even power of two and its rounded root by half of that power."""
    _, exponent = math.frexp(x)
    half = exponent >> 1
    scaled = math.ldexp(root, -half)
    return math.fma(-scaled, scaled, math.ldexp(x, -2 * half))


@kernel
def _fused_residual[F: fp](a: F, b: F, c: F, fused: F) -> F:
    """A float with the sign of the exact a * b + c minus `fused`, for finite operands.

    The product and its exact error (one fused multiply-add) plus c is an exact sum of three floats, whose sign
    `_sign_carrier` gives. The operands are scaled first where a part would leave the float range: down by 2**-100
    each where the product is above 2**900 or c is above it beside a product above 2**700, and up by 2**600 each
    where the product is below 2**-960 beside a c below 2**-200. A c below 2**-800 beside a product above 2**900 lies
    under every bit of that product, so it only says which side an exact product lies on, and takes part as 2**600
    times itself. A product that cannot move the rounding of a larger c gives the sign of c minus `fused`, or its own
    sign where they are equal."""
    size, beside = math.abs(a * b), math.abs(c)
    tiny = size < 1.0261342003245941e-289 and a != 0.0 and b != 0.0  # 2**-960
    grow = tiny and beside < 6.223015277861142e-61  # 2**-200
    high = beside > 8.452712498170644e270  # 2**900
    shrink = size > 8.452712498170644e270 or (high and size > 5.260135901548374e210)  # 2**900, 2**700
    under = shrink and beside < 1.499696813895631e-241  # 2**-800
    down, up = a.dtype(7.888609052210118e-31), a.dtype(4.149515568880993e180)  # 2**-100, 2**600
    factor = down if shrink else up if grow else a.dtype(1.0)
    x, y, addend = a * factor, b * factor, c * up if under else c * factor * factor
    product = x * y
    exact = _sign_carrier(
        product + addend - fused * factor * factor, _sum_error(product, addend), math.fma(x, y, -product)
    )
    lone = math.copysign(1.0, a) * math.copysign(1.0, b) if a != 0.0 and b != 0.0 else a.dtype(0.0)
    held = c - fused if c != fused else lone  # c decides, unless the product is all that separates them
    return lone if tiny and not grow else held if high and not shrink else exact


def sum_down[F: fp](a: F, b: F) -> F:
    """a + b rounded toward minus infinity.

    An exact zero sum is -0 unless both operands are +0 (IEEE 754)."""
    total = a + b
    residual = _sum_error(a, b)
    finite = a - a == 0.0 and b - b == 0.0
    positive = total - total
    plus = a == 0.0 and b == 0.0 and 1.0 / a > 0.0 and 1.0 / b > 0.0
    zero = positive if plus else -positive
    return total if not finite else zero if total == 0.0 and residual == 0.0 else _lowered(total, residual)


def sum_up[F: fp](a: F, b: F) -> F:
    """a + b rounded toward plus infinity.

    An exact zero sum is +0 unless both operands are -0 (IEEE 754)."""
    total = a + b
    residual = _sum_error(a, b)
    finite = a - a == 0.0 and b - b == 0.0
    positive = total - total
    minus = a == 0.0 and b == 0.0 and 1.0 / a < 0.0 and 1.0 / b < 0.0
    zero = -positive if minus else positive
    return total if not finite else zero if total == 0.0 and residual == 0.0 else _raised(total, residual)


def sum_inward[F: fp](a: F, b: F) -> F:
    """a + b rounded toward zero.

    An exact zero sum is +0 unless both operands are -0 (IEEE 754)."""
    total = a + b
    residual = _sum_error(a, b)
    finite = a - a == 0.0 and b - b == 0.0
    positive = total - total
    minus = a == 0.0 and b == 0.0 and 1.0 / a < 0.0 and 1.0 / b < 0.0
    zero = -positive if minus else positive
    return total if not finite else zero if total == 0.0 and residual == 0.0 else _inward(total, residual)


def product_down[F: fp](a: F, b: F) -> F:
    """a * b rounded toward minus infinity.

    A zero or non-finite operand takes the IEEE product, sign included."""
    product = a * b
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return product if plain else _lowered(product, _product_residual(a, b, product))


def product_up[F: fp](a: F, b: F) -> F:
    """a * b rounded toward plus infinity.

    A zero or non-finite operand takes the IEEE product, sign included."""
    product = a * b
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return product if plain else _raised(product, _product_residual(a, b, product))


def product_inward[F: fp](a: F, b: F) -> F:
    """a * b rounded toward zero.

    A zero or non-finite operand takes the IEEE product, sign included."""
    product = a * b
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return product if plain else _inward(product, _product_residual(a, b, product))


def quotient_down[F: fp](a: F, b: F) -> F:
    """a / b rounded toward minus infinity.

    A zero or non-finite operand takes the IEEE quotient."""
    quotient = a / b
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return quotient if plain else _lowered(quotient, _quotient_residual(a, b, quotient))


def quotient_up[F: fp](a: F, b: F) -> F:
    """a / b rounded toward plus infinity.

    A zero or non-finite operand takes the IEEE quotient."""
    quotient = a / b
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return quotient if plain else _raised(quotient, _quotient_residual(a, b, quotient))


def quotient_inward[F: fp](a: F, b: F) -> F:
    """a / b rounded toward zero.

    A zero or non-finite operand takes the IEEE quotient."""
    quotient = a / b
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return quotient if plain else _inward(quotient, _quotient_residual(a, b, quotient))


def reciprocal_down[F: fp](x: F) -> F:
    """1 / x rounded toward minus infinity."""
    return rounded.div_rd(x.dtype(1.0), x)


def reciprocal_up[F: fp](x: F) -> F:
    """1 / x rounded toward plus infinity."""
    return rounded.div_ru(x.dtype(1.0), x)


def reciprocal_inward[F: fp](x: F) -> F:
    """1 / x rounded toward zero."""
    return rounded.div_rz(x.dtype(1.0), x)


def root_down[F: fp](x: F) -> F:
    """sqrt(x) rounded toward minus infinity, which for a root is also toward zero.

    Zero, infinity, a negative x and a NaN take the IEEE root."""
    root = math.sqrt(x)
    return _lowered(root, _root_residual(x, root)) if x - x == 0.0 and x > 0.0 else root


def root_up[F: fp](x: F) -> F:
    """sqrt(x) rounded toward plus infinity.

    Zero, infinity, a negative x and a NaN take the IEEE root."""
    root = math.sqrt(x)
    return _raised(root, _root_residual(x, root)) if x - x == 0.0 and x > 0.0 else root


def fused_down[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward minus infinity.

    An exact zero is -0 unless both terms are +0 (IEEE 754)."""
    fused = math.fma(a, b, c)
    residual = _fused_residual(a, b, c, fused)
    finite = a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    positive = fused - fused
    plus = 1.0 / (a * b) > 0.0 and 1.0 / c > 0.0
    zero = positive if plus else -positive
    return fused if not finite else zero if fused == 0.0 and residual == 0.0 else _lowered(fused, residual)


def fused_up[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward plus infinity.

    An exact zero is +0 unless both terms are -0 (IEEE 754)."""
    fused = math.fma(a, b, c)
    residual = _fused_residual(a, b, c, fused)
    finite = a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    positive = fused - fused
    minus = 1.0 / (a * b) < 0.0 and 1.0 / c < 0.0
    zero = -positive if minus else positive
    return fused if not finite else zero if fused == 0.0 and residual == 0.0 else _raised(fused, residual)


def fused_inward[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward zero.

    An exact zero is +0 unless both terms are -0 (IEEE 754)."""
    fused = math.fma(a, b, c)
    residual = _fused_residual(a, b, c, fused)
    finite = a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    positive = fused - fused
    minus = 1.0 / (a * b) < 0.0 and 1.0 / c < 0.0
    zero = -positive if minus else positive
    return fused if not finite else zero if fused == 0.0 and residual == 0.0 else _inward(fused, residual)


def ndtr[F: fp](x: F) -> F:
    """ndtr in float64, with the float64 splitter and rounding of 1 / sqrt(2) (see `normal._erfc_corrected`)."""
    return 0.5 * _erfc_corrected(-x, 134217729.0, -4.8336466567264565e-17)


def log_ndtr[F: fp](x: F) -> F:
    """log_ndtr in float64, with the float64 splitter and rounding of 1 / sqrt(2) (see `normal._log_ndtr`)."""
    return _log_ndtr(x, 134217729.0, -4.8336466567264565e-17)


def gelu[F: fp](x: F) -> F:
    """X * Phi(x) in float64, with the float64 splitter and rounding of 1 / sqrt(2) (see `normal._erfc_corrected`)."""
    return 0.5 * x * _erfc_corrected(-x, 134217729.0, -4.8336466567264565e-17)
