"""The arithmetic of a fraction of two integers, written over its parts.

A rational value is a signed numerator over an unsigned denominator above zero of the same width (owner,
2026-11-20), and the two share no factor, so two equal fractions hold the same bits and zero is 0/1. Each row keeps
that form. A row computes on the size of the numerator, an unsigned integer of the denominator's type, and places
the sign last (`_placed`), so a product of a numerator and a denominator stays in one type. The sign travels as
a signed integer that is below zero where the fraction is, as the exclusive or of 2 numerators is where a product
is. A sum, a product and a
quotient divide by the greatest common divisors before they multiply, as Knuth's Algorithm 4.5.1 does; past the type
they raise OverflowError, since every product and sum of parts is a checked one, and nothing is computed in a wider
type (owner, 2026-11-18). A comparison multiplies across in the type of the denominators, checked alike. A zero
divisor is an integer division by zero.

The capture compiler calls a row for each operator of a rational value (`Capture.rational_binary`), and `krn.math`
registers the rows of its functions.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.integer import sint, u1, uint
from ..types.numbers.rational import frac


@kernel
def _placed[Q: frac, S: sint, U: uint](like: Q, sign: S, size: U, den: U) -> Q:
    """`size` over `den` as written, negative where `sign` is, as a fraction of the type of `like`.

    A size past the numerator's type raises OverflowError. The type holds one more value below zero than above, so a
    negative size is converted one short and stepped back."""
    step = math.where((sign < 0) and (size != 0), like.den.dtype(1), like.den.dtype(0))
    held = math.checked_cast(size - step, like.num.dtype)
    return like.dtype(math.where(sign < 0, -held - step.to(like.num.dtype), held), den)


@kernel
def _lowest[Q: frac, S: sint, U: uint](like: Q, sign: S, size: U, den: U) -> Q:
    """`size` over `den` in lowest terms, negative where `sign` is. A zero `den` divides by zero."""
    shared = math.gcd(size, den)
    return _placed(like, sign, size // shared, (den // den) * (den // shared))  # den // den raises for a zero


@kernel
def reduced[Q: frac](x: Q) -> Q:
    """Any numerator over any denominator in lowest terms; a zero denominator divides by zero."""
    return _lowest(x, x.num, math.abs(x.num).to(x.den.dtype), x.den)


@kernel
def lowest[Q: frac](x: Q) -> Q:
    """`reduced` of a pair whose denominator was written signed: its sign moves to the numerator."""
    under = x.den.to(x.num.dtype)
    size = math.abs(x.num).to(x.den.dtype)
    return _lowest(x, x.num ^ under, size, math.abs(under).to(x.den.dtype))


@kernel
def total[Q: frac](x: Q, y: Q) -> Q:
    """x + y: the denominators share `common`, and the scaled sum shares `again` with it.

    The scaled numerators are sizes: two of one sign add, checked, and two of different signs leave the larger less
    the smaller, with the sign of the larger."""
    common = math.gcd(x.den, y.den)
    left = x.den // common
    mine = math.checked_mul(math.abs(x.num).to(x.den.dtype), y.den // common)
    other = math.checked_mul(math.abs(y.num).to(x.den.dtype), left)
    apart = (x.num < 0) != (y.num < 0)
    added = math.checked_add(math.where(apart, mine - mine, mine), other)  # checked only where the signs agree
    size = math.where(apart, math.where(mine > other, mine - other, other - mine), added)
    again = math.gcd(size, common)
    sign = math.where(apart and (other > mine), y.num, x.num)
    return _placed(x, sign, size // again, math.checked_mul(left, y.den // again))


@kernel
def difference[Q: frac](x: Q, y: Q) -> Q:
    return total(x, negative(y))


@kernel
def product[Q: frac](x: Q, y: Q) -> Q:
    """x * y: each numerator is reduced against the other value's denominator first."""
    mine, other = math.abs(x.num).to(x.den.dtype), math.abs(y.num).to(x.den.dtype)
    first, second = math.gcd(mine, y.den), math.gcd(other, x.den)
    size = math.checked_mul(mine // first, other // second)
    return _placed(x, x.num ^ y.num, size, math.checked_mul(x.den // second, y.den // first))


@kernel
def quotient[Q: frac](x: Q, y: Q) -> Q:
    """x / y, the product of x and the reciprocal of y. A zero y divides by zero."""
    return product(x, reciprocal(y))


@kernel
def reciprocal[Q: frac](x: Q) -> Q:
    """1 / x: the parts change places, and the sign stays on the numerator.

    A zero x divides by zero, and a denominator past the numerator's type raises OverflowError."""
    size = math.abs(x.num).to(x.den.dtype)
    return _placed(x, x.num, (size // size) * x.den, size)  # size // size raises for a zero x


@kernel
def negative[Q: frac](x: Q) -> Q:
    return x.dtype(-x.num, x.den)


@kernel
def magnitude[Q: frac](x: Q) -> Q:
    return x.dtype(math.abs(x.num), x.den)


@kernel
def direction[Q: frac](x: Q) -> Q:
    """-1, 0 or 1 as a fraction over one."""
    return x.dtype(math.sign(x.num), 1)


@kernel
def squared[Q: frac](x: Q) -> Q:
    return x.dtype(math.checked_mul(x.num, x.num), math.checked_mul(x.den, x.den))


@kernel
def below[Q: frac](x: Q) -> Q:
    """The largest whole number that is not above x, over one."""
    size = math.abs(x.num).to(x.den.dtype)
    more = math.where((x.num < 0) and (size % x.den != 0), x.den.dtype(1), x.den.dtype(0))
    return _placed(x, x.num, size // x.den + more, x.den.dtype(1))


@kernel
def above[Q: frac](x: Q) -> Q:
    """The smallest whole number that is not below x, over one."""
    size = math.abs(x.num).to(x.den.dtype)
    more = math.where((x.num > 0) and (size % x.den != 0), x.den.dtype(1), x.den.dtype(0))
    return _placed(x, x.num, size // x.den + more, x.den.dtype(1))


@kernel
def toward_zero[Q: frac](x: Q) -> Q:
    """x without its fraction, over one."""
    return _placed(x, x.num, math.abs(x.num).to(x.den.dtype) // x.den, x.den.dtype(1))


@kernel
def nearest[Q: frac](x: Q) -> Q:
    """The whole number nearest to x, a tie at the even one, over one.

    The rule is the same on both sides of zero, so it is taken on the size."""
    size = math.abs(x.num).to(x.den.dtype)
    whole, rest = size // x.den, size % x.den
    raised = (rest > x.den - rest) or ((rest == x.den - rest) and (whole % 2 != 0))
    return _placed(x, x.num, whole + math.where(raised, x.den.dtype(1), x.den.dtype(0)), x.den.dtype(1))


@kernel
def larger[Q: frac](x: Q, y: Q) -> Q:
    return x if less(y, x) else y


@kernel
def smaller[Q: frac](x: Q, y: Q) -> Q:
    return x if less(x, y) else y


@kernel
def less[Q: frac](x: Q, y: Q) -> u1:
    """x < y by the products across of the sizes, taken in the type of the denominators.

    A product that leaves that type raises. Below zero the larger size is the smaller value."""
    mine = math.checked_mul(math.abs(x.num).to(x.den.dtype), y.den)
    other = math.checked_mul(math.abs(y.num).to(x.den.dtype), x.den)
    below = (x.num < 0) and ((y.num >= 0) or (mine > other))
    return u1(below or ((x.num >= 0) and (y.num > 0) and (mine < other)))


@kernel
def equal[Q: frac](x: Q, y: Q) -> u1:
    """x == y: both are in lowest terms, so equal values have equal parts."""
    return u1((x.num == y.num) and (x.den == y.den))
