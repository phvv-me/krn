"""Functions of 2 half precision values built from the functions their type already has.

`atan2` and `pow` have a device function for `f32` and `f64` and none for `f16` or `bf16`, and a function of 2 values
has too many pairs for a table, so their half forms are written here in the type itself: the arctangent, the
logarithm and the exponential the type has (a device function or a table of every code), and pi as 2 terms of the
type. Nothing is computed in a wider type (owner, 2026-11-18: "build everything using the native hardware or the
other functions that exist from that type already"). They are not correctly rounded: each rounds a few times, and
the math table holds the bound each reaches on each device.

`krn.math` registers the rows for `f16` and `bf16` on the targets that have no form of the function for the type.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types import info
from ..types.numbers.floating import fp


@kernel
def angle[H: fp](y: H, x: H) -> H:
    """The angle of the point (x, y), as C's atan2: the arctangent of the smaller size over the larger, taken from a
    quarter turn where y is the larger, from a half turn where x is negative, with the sign of y.

    2 equal sizes have a quotient of one, 2 infinities included, and 2 zeros of zero, so the special values follow."""
    unit = 1.0 / info(y.dtype).eps
    high = int(3.141592653589793 * unit / 2.0 + 0.5) * 2.0 / unit
    height, width = math.abs(y), math.abs(x)
    steep = height > width
    ratio = math.where(steep, width, height) / math.where(steep, height, width)
    slope = math.atan(math.where(height == width, math.where(height == 0.0, height, 1.0), ratio))
    raised = math.where(steep, (high / 2.0 - slope) + (3.141592653589793 - high) / 2.0, slope)
    turned = math.where(math.signbit(x), (high - raised) + (3.141592653589793 - high), raised)
    return math.copysign(turned, y)


@kernel
def _signed[H: fp](x: H, y: H, size: H) -> H:
    """`size` with the sign a power of the base x has: minus where the base is negative and y is odd, and a NaN in
    place of it where the base is below zero and y is not whole."""
    whole = y == math.trunc(y)
    odd = whole and math.abs(math.remainder(y, y * 0.0 + 2.0)) == 1.0
    return math.where(x < 0.0 and not whole, math.nan, math.where(math.signbit(x) and odd, -size, size))


@kernel
def power[H: fp](x: H, y: H) -> H:
    """x to the y, as C's pow: 2 to the y times the base-two logarithm of the size of x, with the sign and the
    special values of the base.

    The product in the exponent is rounded once and what it lost is put back as a factor, where both are finite. Any
    base to the zero and one to any power are one, as is minus one to an infinite power."""
    scale = math.log2(math.abs(x))
    exponent = y * scale
    lost = math.fma(y, scale, -exponent) * 0.6931471805599453
    base = math.exp2(exponent)
    size = math.where(lost - lost == 0.0 and base - base == 0.0, base + base * lost, base)
    endless = y == y and y - y != 0.0
    flat = y == 0.0 or x == 1.0 or (math.abs(x) == 1.0 and endless)
    return math.where(flat, 1.0, _signed(x, y, size))
