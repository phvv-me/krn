"""IEEE remainder and remquo as plain krn code, exact for every finite pair: |x| is reduced modulo |y| by subtracting
|y| * 2**k, level by level from the largest. Each subtraction is exact (its operands lie within a factor of two, so
Sterbenz applies), so the partial remainder is exact at every step, and the quotient's low three bits fall out of the
same loop, because the level-k subtraction adds 2**k to the quotient."""

from krn import math
from krn._internals.operation import operation
from krn.types import i32
from krn.types.numbers.floating import fp


@operation
def partial_remainder[F: fp](ax: F, ay: F) -> tuple[F, i32]:
    """|x| modulo |y| for non-negative operands with |y| nonzero and finite: (m, q) with |x| = n |y| + m, 0 <= m < |y|,
    and q the quotient n modulo 8. A |x| below |y| gives m = |x| and q = 0."""
    _, ex = math.frexp(ax)
    _, ey = math.frexp(ay)
    span = math.where(ex > ey, ex - ey, ex * 0)
    t = math.ldexp(ay, span)
    t = math.where(t > ax, t * 0.5, t)
    low = span * 0
    for _ in range(span + 2):
        subtract = (ax >= t) and (t >= ay)
        level = math.where(t == ay * 4.0, low * 0 + 4, math.where(t == ay * 2.0, low * 0 + 2, low * 0))
        level = math.where(t == ay, low * 0 + 1, level)
        low = low + math.where(subtract, level, low * 0)
        ax = math.where(subtract, ax - t, ax)
        t = t * 0.5
    return ax, low & 7


@operation
def remainder[F: fp](x: F, y: F) -> F:
    """The IEEE remainder of x by y: x - n y for the integer n nearest to x / y, ties to the even n. The result has the
    sign of x and magnitude at most |y| / 2. A zero y, an infinite x or a NaN gives NaN; an infinite y gives x.
    Exact."""
    m, low = partial_remainder(math.abs(x), math.abs(y))
    half = math.abs(y) - m
    up = m > half
    odd_tie = (m == half) and ((low & 1) == 1)
    round_up = up or odd_tie
    value = math.copysign(math.where(round_up, half, m), math.where(round_up, -x, x))
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, value)


@operation
def remquo[F: fp](x: F, y: F) -> tuple[F, i32]:
    """The IEEE remainder of x by y, with the quotient's sign (that of x / y) and its last three bits, as C's remquo.
    The quotient is 0 where the remainder is NaN. Exact."""
    m, low = partial_remainder(math.abs(x), math.abs(y))
    half = math.abs(y) - m
    up = m > half
    odd_tie = (m == half) and ((low & 1) == 1)
    round_up = up or odd_tie
    value = math.copysign(math.where(round_up, half, m), math.where(round_up, -x, x))
    count = (low + math.where(round_up, low * 0 + 1, low * 0)) & 7
    negative = math.copysign(1.0, x) * math.copysign(1.0, y) < 0.0
    quotient = math.where(negative, low * 0 - count, count)
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, value), math.where(invalid, low * 0, quotient)


def truncated[F: fp](x: F, y: F) -> F:
    """The remainder of x by y with the quotient rounded toward zero, as C's fmod: the reduced |x| with the sign of x.
    A zero y, an infinite x or a NaN gives NaN; an infinite y gives x. Exact, and the form of a type whose target has
    no instruction for it."""
    reduced, _ = partial_remainder(math.abs(x), math.abs(y))
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, math.copysign(reduced, x))
