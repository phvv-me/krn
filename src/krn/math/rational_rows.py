"""The arithmetic of a fraction of two integers, written over its parts.

A rational value is a numerator and a denominator above zero that share no factor, so two equal fractions hold the
same bits and zero is 0/1. Each row keeps that form. A sum, a product and a quotient divide by the greatest common
divisors before they multiply, as Knuth's Algorithm 4.5.1 does, so a part leaves its type only when the reduced result
does; past that it raises OverflowError, since every product and sum of parts is a checked one, and nothing is
computed in a wider type (owner, 2026-11-18). A comparison multiplies across in the type of the parts, checked
alike. A zero divisor is an integer division by zero.

The capture compiler calls a row for each operator of a rational value (`Capture.rational_binary`), and `krn.math`
registers the rows of its functions.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.integer import u1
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
    top = math.checked_add(math.checked_mul(x.num, y.den // common), math.checked_mul(y.num, left))
    again = math.gcd(top, common)
    return x.dtype(top // again, math.checked_mul(left, y.den // again))


@kernel
def difference[Q: rat](x: Q, y: Q) -> Q:
    return total(x, negative(y))


@kernel
def product[Q: rat](x: Q, y: Q) -> Q:
    """x * y: each numerator is reduced against the other value's denominator first."""
    first, second = math.gcd(x.num, y.den), math.gcd(y.num, x.den)
    num = math.checked_mul(x.num // first, y.num // second)
    return x.dtype(num, math.checked_mul(x.den // second, y.den // first))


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
    return x.dtype(math.checked_mul(x.num, x.num), math.checked_mul(x.den, x.den))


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
    """x < y by the products across, taken in the type of the parts: a product that leaves it raises."""
    return u1(math.checked_mul(x.num, y.den) < math.checked_mul(y.num, x.den))


@kernel
def equal[Q: rat](x: Q, y: Q) -> u1:
    """x == y: both are in lowest terms, so equal values have equal parts."""
    return u1((x.num == y.num) and (x.den == y.den))
