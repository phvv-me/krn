"""IEEE remainder and remquo as plain krn code, exact for every finite pair: |x| is reduced modulo |y| by subtracting
|y| * 2**k, level by level from the largest. Each subtraction is exact (its operands lie within a factor of two, so
Sterbenz applies), so the partial remainder is exact at every step, and the quotient's low three bits fall out of the
same loop, because the level-k subtraction adds 2**k to the quotient."""

from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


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
