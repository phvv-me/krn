"""Results rounded down, in float32 and float64: the float nearest the exact value, stepped by the sign of what is left.

Up is down of the opposite value, and toward zero is down of the value's size, so `rounded` writes both from these."""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from .core._sign_carrier import _sign_carrier


@kernel
def turned[F: fp](x: F, nearest: F) -> F:
    """`x` where `nearest` is above zero, else its opposite."""
    return x if nearest > 0.0 else -x


@kernel
def _lowered[F: fp](nearest: F, residual: F) -> F:
    """The largest float not above the exact value, which lies beside `nearest` on the side that `residual` signs."""
    return math.nextafter(nearest, -math.inf) if residual < 0.0 or nearest == math.inf else nearest


@kernel
def _sum_error[F: fp](a: F, b: F) -> F:
    """The exact error of a + b with a finite sum: a + b equals its float plus this value."""
    total, ahead = a + b, math.abs(a) >= math.abs(b)
    larger = a if ahead else b
    return (b if ahead else a) - (total - larger)


@kernel
def sum_down[F: fp](a: F, b: F) -> F:
    """a + b rounded toward minus infinity.

    The opposite of -a - b is a + b with an exact zero as IEEE 754 rounds it down: -0 unless both operands are +0. Two
    small operands grow by 2**32 first, so that their error is no subnormal."""
    nearest = -(-a - b)
    small = math.abs(a) < 1.9807040628566084e28 and math.abs(b) < 1.9807040628566084e28
    grown = a.dtype(4294967296.0) if small else a.dtype(1.0)
    finite = a - a == 0.0 and b - b == 0.0
    return _lowered(nearest, _sum_error(a * grown, b * grown)) if finite else nearest


@kernel
def product_down[F: fp](a: F, b: F) -> F:
    """a * b rounded toward minus infinity."""
    nearest = a * b
    first, high = math.frexp(a)
    second, low = math.frexp(b)
    residual = math.fma(first, second, -math.ldexp(nearest, -(high + low)))
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return nearest if plain else _lowered(nearest, residual)


@kernel
def quotient_down[F: fp](a: F, b: F) -> F:
    """a / b rounded toward minus infinity."""
    nearest = a / b
    first, high = math.frexp(a)
    second, low = math.frexp(b)
    left = math.fma(-math.ldexp(nearest, low - high), second, first)
    plain = not (a - a == 0.0 and b - b == 0.0) or a == 0.0 or b == 0.0
    return nearest if plain else _lowered(nearest, turned(left, b))


@kernel
def _root_residual[F: fp](x: F, root: F) -> F:
    """A float with the sign of x minus the square of `root`, for a positive finite x."""
    _, exponent = math.frexp(x)
    half = exponent >> 1
    scaled = math.ldexp(root, -half)
    return math.fma(-scaled, scaled, math.ldexp(x, -2 * half))


@kernel
def root_down[F: fp](x: F) -> F:
    """sqrt(x) rounded toward minus infinity, which for a root is also toward zero."""
    root = math.sqrt(x)
    return _lowered(root, _root_residual(x, root)) if x - x == 0.0 and x > 0.0 else root


@kernel
def root_up[F: fp](x: F) -> F:
    """sqrt(x) rounded toward plus infinity."""
    root = math.sqrt(x)
    return -_lowered(-root, -_root_residual(x, root)) if x - x == 0.0 and x > 0.0 else root


@kernel
def _fused_residual[F: fp](a: F, b: F, c: F, fused: F) -> F:
    """A float with the sign of a * b + c minus `fused`, exact where no part of the product leaves the normal floats."""
    product = a * b
    return _sign_carrier(product + c - fused, _sum_error(product, c), math.fma(a, b, -product))


@kernel
def _scaled_residual[F: fp](a: F, b: F, c: F, fused: F) -> F:
    """`_fused_residual` for float64 operands of any size, which are scaled into the middle of its range first."""
    size, beside = math.abs(a * b), math.abs(c)
    tiny = size < 1.0261342003245941e-289 and a != 0.0 and b != 0.0
    grow = tiny and beside < 6.223015277861142e-61
    high = beside > 8.452712498170644e270
    shrink = size > 8.452712498170644e270 or (high and size > 5.260135901548374e210)
    under = shrink and beside < 1.499696813895631e-241
    down, up = a.dtype(7.888609052210118e-31), a.dtype(4.149515568880993e180)
    factor = down if shrink else up if grow else a.dtype(1.0)
    x, y, addend = a * factor, b * factor, c * up if under else c * factor * factor
    product = x * y
    exact = _sign_carrier(
        product + addend - fused * factor * factor, _sum_error(product, addend), math.fma(x, y, -product)
    )
    lone = math.copysign(1.0, a) * math.copysign(1.0, b) if a != 0.0 and b != 0.0 else a.dtype(0.0)
    held = c - fused if c != fused else lone
    return lone if tiny and not grow else held if high and not shrink else exact


@kernel
def _fused_lowered[F: fp](a: F, b: F, c: F, nearest: F, residual: F) -> F:
    """a * b + c rounded toward minus infinity, from its nearest float and the sign of what is left of it.

    An exact zero is signed as `sum_down` signs it, by a turned sum: a turned fma loses the sign on a CPU of ARM."""
    zero = nearest == 0.0 and residual == 0.0
    finite = a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    return nearest if not finite else -(-(a * b) - c) if zero else _lowered(nearest, residual)


@kernel
def fused_down[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward minus infinity."""
    nearest = math.fma(a, b, c)
    return _fused_lowered(a, b, c, nearest, _fused_residual(a, b, c, nearest))


@kernel
def wide_fused_down[F: fp](a: F, b: F, c: F) -> F:
    """`fused_down` in float64."""
    nearest = math.fma(a, b, c)
    return _fused_lowered(a, b, c, nearest, _scaled_residual(a, b, c, nearest))
