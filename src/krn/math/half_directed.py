"""The sum, the product and the quotient of 2 half precision values rounded toward one side, in the type itself.

Each row takes the result the type rounds to nearest and steps it one place where the exact result lies on the other
side of it: toward minus infinity, plus infinity or zero. The side is the sign of the exact residual. A sum reads it
from the error of the sum, which the type holds exactly (Dekker's Fast2Sum). A product and a quotient read it from an
exact comparison of integers: the significands of 2 halves multiply into 22 bits at most, so that product is formed
in a `u32`, an integer, and no float wider than the operand's is computed. An overflow, an underflow and a subnormal
result need no case of their own: the place next to an infinity is the largest finite value, and the place next to a
zero the smallest subnormal. An exact zero sum takes the sign IEEE 754 gives it in each mode.

`krn.math` registers the rows for `f16` and `bf16` on the targets that have no directed instruction for them.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types import info
from ..types.numbers.floating import fp
from ..types.numbers.integer import i32, u1, u16, u32
from .half_rows import _above, _below


@kernel
def _parts[H: fp](x: H) -> tuple[u32, i32]:
    """The significand of a finite x as an integer, and its exponent field: x is their product with a power of two.

    A subnormal has no hidden bit and counts from the field of 1, so every finite value is split exactly."""
    size = math.bitcast(x, u16) & 0x7FFF
    unit = int(1.0 / info(x.dtype).eps)  # 2**digits, the place of the exponent field: 1024 in f16, 128 in bf16
    field = size // unit
    fraction = size & (unit - 1)
    significand = math.where(field == 0, fraction, fraction | unit)
    return significand.to(u32), math.max(field, field * 0 + 1).to(i32)


@kernel
def _order[H: fp](x: H, y: H, z: H) -> i32:
    """The sign of |x| * |y| - |z| for 3 finite values, exactly: 1, 0 or -1.

    The product of the 2 significands and the third significand are brought to one power of two by a shift of at
    most 21 places, which a `u32` holds; past that distance the larger power of two decides."""
    unit = int(1.0 / info(x.dtype).eps)
    first, high = _parts(x)
    second, low = _parts(y)
    third, own = _parts(z)
    product = first * second
    places = own - high - low + (16384 // unit - 1) + (10 if unit == 1024 else 7)  # of z above the product's unit
    lifted = third << math.min(math.max(places, places * 0), places * 0 + 21).to(u32)
    raised = product << math.min(math.max(-places, places * 0), places * 0 + 10).to(u32)
    one = places * 0 + 1
    near = math.where(raised > lifted, one, math.where(raised < lifted, -one, one * 0))
    above = math.where(third > 0, -one, math.where(product > 0, one, one * 0))  # z stands more than 21 places up
    below = math.where(product > 0, one, math.where(third > 0, -one, one * 0))  # z stands more than 10 places down
    return math.where(places > 21, above, math.where(places < -10, below, near))


@kernel
def _is_finite[H: fp](x: H) -> u1:
    """Whether x is a number that is no infinity, read from its exponent field."""
    unit = int(1.0 / info(x.dtype).eps)
    return u1((math.bitcast(x, u16) & 0x7FFF) // unit != 32768 // unit - 1)


@kernel
def _signed[H: fp](nearest: H, size: i32) -> i32:
    """The sign of the exact result minus `nearest`, from `size`, the sign of the difference of their sizes."""
    return math.where(math.bitcast(nearest, u16) >= 0x8000, -size, size)


@kernel
def _overflowed[H: fp](nearest: H) -> i32:
    """The sign of an exact finite result minus the infinity it rounded to: -1 under plus infinity, 1 over minus."""
    one = (math.bitcast(nearest, u16) & 0x7FFF).to(i32) * 0 + 1
    return math.where(math.bitcast(nearest, u16) >= 0x8000, one, -one)


@kernel
def _product_excess[H: fp](a: H, b: H) -> tuple[H, i32]:
    """The product rounded to nearest, and the sign of the exact product minus it; 0 where an operand is not finite."""
    nearest = a * b
    size = _order(a, b, nearest)
    exact = not (_is_finite(a) and _is_finite(b))
    excess = math.where(_is_finite(nearest), _signed(nearest, size), _overflowed(nearest))
    return nearest, math.where(exact, excess * 0, excess)


@kernel
def _quotient_excess[H: fp](a: H, b: H) -> tuple[H, i32]:
    """The quotient rounded to nearest, and the sign of the exact quotient minus it; 0 where it is exact by rule.

    A divisor of zero and an operand that is not finite give an exact infinity, zero or NaN. The quotient is too
    large in size where its product with the divisor exceeds the dividend."""
    nearest = a / b
    size = -_order(nearest, b, a)
    exact = not (_is_finite(a) and _is_finite(b)) or b == 0.0
    excess = math.where(_is_finite(nearest), _signed(nearest, size), _overflowed(nearest))
    return nearest, math.where(exact, excess * 0, excess)


@kernel
def _sum_error[H: fp](a: H, b: H) -> u16:
    """The bits of the exact error of a + b for 2 finite values with a finite sum, up to a power of two.

    The error is the smaller operand less what the sum took of it, exact in the type (Dekker's Fast2Sum). 2 operands
    below one are first scaled by 2**digits, which is exact: the error of a sum that small can be subnormal, which a
    device that flushes subnormals reads as zero, and the scaled error has the same sign and is normal."""
    scale = 1.0 / info(a.dtype).eps
    one = math.bitcast(a * 0.0 + 1.0, u16) & 0x7FFF
    small = (math.bitcast(a, u16) & 0x7FFF) < one and (math.bitcast(b, u16) & 0x7FFF) < one
    first = math.where(small, a * scale, a)
    second = math.where(small, b * scale, b)
    larger = (math.bitcast(a, u16) & 0x7FFF) >= (math.bitcast(b, u16) & 0x7FFF)
    total = first + second
    return math.bitcast(math.where(larger, second, first) - (total - math.where(larger, first, second)), u16)


@kernel
def _sum_excess[H: fp](a: H, b: H) -> tuple[H, i32]:
    """The sum rounded to nearest, and the sign of the exact sum minus it; 0 where an operand is not finite."""
    nearest = a + b
    error = _sum_error(a, b)
    one = (error & 0x7FFF).to(i32) * 0 + 1
    residual = math.where((error & 0x7FFF) == 0, one * 0, math.where(error >= 0x8000, -one, one))
    excess = math.where(_is_finite(nearest), residual, _overflowed(nearest))
    return nearest, math.where(_is_finite(a) and _is_finite(b), excess, excess * 0)


@kernel
def _down[H: fp](nearest: H, excess: i32) -> H:
    """`nearest`, or the value next below it where the exact result is below it."""
    return math.where(excess < 0, _below(nearest), nearest)


@kernel
def _up[H: fp](nearest: H, excess: i32) -> H:
    """`nearest`, or the value next above it where the exact result is above it."""
    return math.where(excess > 0, _above(nearest), nearest)


@kernel
def _inward[H: fp](nearest: H, excess: i32) -> H:
    """`nearest`, or the value next toward zero where the exact result is nearer zero."""
    return math.where(math.bitcast(nearest, u16) >= 0x8000, _up(nearest, excess), _down(nearest, excess))


@kernel
def sum_down[H: fp](a: H, b: H) -> H:
    """a + b rounded toward minus infinity. An exact zero sum is -0 unless both operands are +0 (IEEE 754)."""
    nearest, excess = _sum_excess(a, b)
    plus = (math.bitcast(a, u16) | math.bitcast(b, u16)) == 0
    zero = nearest == 0.0 and excess == 0 and not plus
    return math.where(zero, math.bitcast(math.bitcast(nearest, u16) | 0x8000, a.dtype), _down(nearest, excess))


@kernel
def sum_up[H: fp](a: H, b: H) -> H:
    """a + b rounded toward plus infinity. An exact zero sum is +0 unless both operands are -0, as to nearest."""
    nearest, excess = _sum_excess(a, b)
    return _up(nearest, excess)


@kernel
def sum_inward[H: fp](a: H, b: H) -> H:
    """a + b rounded toward zero. An exact zero sum is +0 unless both operands are -0, as to nearest."""
    nearest, excess = _sum_excess(a, b)
    return _inward(nearest, excess)


@kernel
def product_down[H: fp](a: H, b: H) -> H:
    """a * b rounded toward minus infinity: the largest value of the type not above the exact product."""
    nearest, excess = _product_excess(a, b)
    return _down(nearest, excess)


@kernel
def product_up[H: fp](a: H, b: H) -> H:
    """a * b rounded toward plus infinity: the smallest value of the type not below the exact product."""
    nearest, excess = _product_excess(a, b)
    return _up(nearest, excess)


@kernel
def product_inward[H: fp](a: H, b: H) -> H:
    """a * b rounded toward zero."""
    nearest, excess = _product_excess(a, b)
    return _inward(nearest, excess)


@kernel
def quotient_down[H: fp](a: H, b: H) -> H:
    """a / b rounded toward minus infinity: the largest value of the type not above the exact quotient."""
    nearest, excess = _quotient_excess(a, b)
    return _down(nearest, excess)


@kernel
def quotient_up[H: fp](a: H, b: H) -> H:
    """a / b rounded toward plus infinity: the smallest value of the type not below the exact quotient."""
    nearest, excess = _quotient_excess(a, b)
    return _up(nearest, excess)


@kernel
def quotient_inward[H: fp](a: H, b: H) -> H:
    """a / b rounded toward zero."""
    nearest, excess = _quotient_excess(a, b)
    return _inward(nearest, excess)
