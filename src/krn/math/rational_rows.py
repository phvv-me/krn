"""The arithmetic of a fraction of two integers, written over its parts.

A rational value is a numerator and a denominator above zero that share no factor, so two equal fractions hold the
same bits and zero is 0/1. Each row keeps that form. A sum, a product and a quotient divide by the greatest common
divisors before they multiply, as Knuth's Algorithm 4.5.1 does, so a part leaves its type only when the reduced result
does; past that it wraps, as an integer of krn does. A comparison multiplies across in 128 bits, so it is exact
for every width. A zero divisor is an integer division by zero.

The capture compiler calls a row for each operator of a rational value (`Capture.rational_binary`), and `krn.math`
registers the rows of its functions.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.integer import i64, u1, u64
from ..types.numbers.rational import rat


@kernel
def reduced[Q: rat](x: Q) -> Q:
    """Any two parts as the fraction in lowest terms, the sign on the numerator. A zero denominator divides by zero."""
    shared = math.gcd(x.num, x.den)
    sign = math.sign(x.den) * (x.den // x.den)  # the division is what raises for a zero denominator
    return x.dtype(sign * (x.num // shared), sign * (x.den // shared))


@kernel
def total[Q: rat](x: Q, y: Q) -> Q:
    """x + y: the denominators share `common`, and the sum of the scaled numerators shares `again` with it."""
    common = math.gcd(x.den, y.den)
    left = x.den // common
    top = x.num * (y.den // common) + y.num * left
    again = math.gcd(top, common)
    return x.dtype(top // again, left * (y.den // again))


@kernel
def difference[Q: rat](x: Q, y: Q) -> Q:
    return total(x, negative(y))


@kernel
def product[Q: rat](x: Q, y: Q) -> Q:
    """x * y: each numerator is reduced against the other value's denominator first."""
    first, second = math.gcd(x.num, y.den), math.gcd(y.num, x.den)
    return x.dtype((x.num // first) * (y.num // second), (x.den // second) * (y.den // first))


@kernel
def quotient[Q: rat](x: Q, y: Q) -> Q:
    """x / y, the product of x and the reciprocal of y. A zero y divides by zero."""
    return product(x, reciprocal(y))


@kernel
def reciprocal[Q: rat](x: Q) -> Q:
    """1 / x: the parts change places, and the sign stays on the numerator. A zero x divides by zero."""
    sign = math.sign(x.num) * (x.num // x.num)  # the division is what raises for a zero x
    return x.dtype(sign * x.den, sign * x.num)


@kernel
def negative[Q: rat](x: Q) -> Q:
    return x.dtype(-x.num, x.den)


@kernel
def magnitude[Q: rat](x: Q) -> Q:
    return x.dtype(math.abs(x.num), x.den)


@kernel
def direction[Q: rat](x: Q) -> Q:
    """-1, 0 or 1 as a fraction over one."""
    return x.dtype(math.sign(x.num), 1)


@kernel
def squared[Q: rat](x: Q) -> Q:
    return x.dtype(x.num * x.num, x.den * x.den)


@kernel
def below[Q: rat](x: Q) -> Q:
    """The largest whole number that is not above x, over one."""
    return x.dtype(x.num // x.den, 1)


@kernel
def above[Q: rat](x: Q) -> Q:
    """The smallest whole number that is not below x, over one."""
    return x.dtype(-((-x.num) // x.den), 1)


@kernel
def toward_zero[Q: rat](x: Q) -> Q:
    """x without its fraction, over one."""
    return x.dtype(math.where(x.num < 0, -((-x.num) // x.den), x.num // x.den), 1)


@kernel
def nearest[Q: rat](x: Q) -> Q:
    """The whole number nearest to x, a tie at the even one, over one."""
    floor = x.num // x.den
    twice = 2 * (x.num - floor * x.den)
    raised = (twice > x.den) or ((twice == x.den) and (floor % 2 != 0))
    return x.dtype(floor + math.where(raised, 1, 0), 1)


@kernel
def larger[Q: rat](x: Q, y: Q) -> Q:
    return x if less(y, x) else y


@kernel
def smaller[Q: rat](x: Q, y: Q) -> Q:
    return x if less(x, y) else y


@kernel
def less[Q: rat](x: Q, y: Q) -> u1:
    """x < y by the products across, each taken in 128 bits as its high and its low half, so the order is exact
    for parts of every width: the high halves decide, and the low ones, which are unsigned, where those tie."""
    high_left = math.mul64hi(x.num.to(i64), y.den.to(i64))
    high_right = math.mul64hi(y.num.to(i64), x.den.to(i64))
    low_left = (x.num.to(i64) * y.den.to(i64)).to(u64)
    low_right = (y.num.to(i64) * x.den.to(i64)).to(u64)
    return u1((high_left < high_right) or ((high_left == high_right) and (low_left < low_right)))


@kernel
def equal[Q: rat](x: Q, y: Q) -> u1:
    """x == y: both are in lowest terms, so equal values have equal parts."""
    return u1((x.num == y.num) and (x.den == y.den))
