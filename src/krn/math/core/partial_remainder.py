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
    span = ex - ey if ex > ey else ex * 0
    t = math.ldexp(ay, span)
    t = t * 0.5 if t > ax else t
    low = span * 0
    for _ in range(span + 2):
        subtract = (ax >= t) and (t >= ay)
        level = low * 0 + 4 if t == ay * 4.0 else low * 0 + 2 if t == ay * 2.0 else low * 0
        level = low * 0 + 1 if t == ay else level
        low = low + (level if subtract else low * 0)
        ax = ax - t if subtract else ax
        t = t * 0.5
    return ax, low & 7
