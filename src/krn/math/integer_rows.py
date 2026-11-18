"""The integer rows of the functions of `krn.math` that are closed over the integers.

A function of the reals whose result for an integer is an integer of the same type takes that integer: a rounding
leaves it as it is, an extremum picks one operand, a positive difference, a sign taken from another value and a
product with a sum stay whole, and a test of a float's special values has one answer. Each row is
krn source in the operand's own type, so nothing is converted: `floor(i)` is `i`, never a float. A function whose
result leaves the integers (`sqrt`, `exp`, `div`) has no row, and is refused by name with the conversion to write.
`krn.math` registers each row on its function for the integer types it takes.
"""

from .. import math
from ..types.numbers.integer import Integer, i32, u1


def whole[I: Integer](x: I) -> I:
    """An integer is already whole, so every rounding of it is itself."""
    return x


def larger[I: Integer](x: I, y: I) -> I:
    return math.where(x >= y, x, y)


def smaller[I: Integer](x: I, y: I) -> I:
    return math.where(x <= y, x, y)


def rectified[I: Integer](x: I) -> I:
    """max(x, 0): an unsigned integer is itself."""
    return math.where(x < 0, 0, x)


def step[I: Integer](x: I, h0: I) -> I:
    """0 below zero, 1 above it and h0 at zero, in the operand's type."""
    return math.where(x < 0, 0, math.where(x > 0, 1, h0))


def positive_difference[I: Integer](x: I, y: I) -> I:
    """x - y where x is above y, else zero, so the difference of 2 unsigned values never wraps."""
    return math.where(x > y, x - y, 0)


def signed_as[I: Integer](x: I, y: I) -> I:
    """The size of x with the sign of y, where zero counts as positive; an unsigned value is itself.

    The least value of a signed type has no positive twin, and stays itself as it does under `-`."""
    size = math.where(x < 0, 0 - x, x)
    return math.where(y < 0, 0 - size, size)


def product_plus[I: Integer](a: I, b: I, c: I) -> I:
    """a * b + c modulo the width of the type: an integer product has no rounding to fuse."""
    return a * b + c


def never[I: Integer](x: I) -> u1:
    """An integer is no NaN and no infinity."""
    return u1(x != x)


def always[I: Integer](x: I) -> u1:
    """Every integer is finite."""
    return u1(x == x)


def negative[I: Integer](x: I) -> u1:
    """The sign bit of an integer is set when it is below zero; an unsigned integer has none."""
    return u1(x < 0)


def unsigned_sign[I: Integer](x: I) -> I:
    """0 for zero and 1 for any other unsigned integer, which has no negative."""
    return u1(x != 0).to(x.dtype)


def truncated_remainder[I: Integer](x: I, y: I) -> I:
    """x - trunc(x / y) y, with the sign of x, as C's `%` and NumPy's fmod give it.

    `%` floors the quotient, so its remainder has the sign of y, and moves by y where the two signs differ. A zero y
    raises, as `%` does."""
    floored = x % y
    return math.where(floored != 0 and (x < 0) != (y < 0), floored - y, floored)


def whole_exponent[I: Integer](x: I) -> i32:
    """floor(log2 |x|), the place of the highest set bit of the size of x, from the count of its leading zeros. Zero
    gives the minimum of i32, as `ilogb` of a float zero does. The size is read in the unsigned type, which holds the
    size of a signed minimum."""
    size = math.abs_diff(x, x * 0)
    place = (math.clz(size * 0) - 1 - math.clz(size)).to(i32)
    return math.where(x == 0, place * 0 - 2147483647 - 1, place)
