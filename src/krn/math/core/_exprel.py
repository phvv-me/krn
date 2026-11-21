from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _exprel[F: fp](a: F) -> F:
    """(e**a - 1) / a: one at zero, infinity at positive infinity, and expm1(a) / a elsewhere; beyond 88, where expm1
    overflows, e**a / a is e**(a - 88) times e**88 / a, so no intermediate overflows."""
    return math.where(
        a == 0.0,
        1.0,
        math.where(
            a == math.inf,
            math.inf,
            math.where(a > 88.0, math.exp(a - 88.0) * (1.6516362549940e38 / a), math.expm1(a) / a),
        ),
    )
