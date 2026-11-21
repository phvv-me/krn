from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _li2_small[F: fp](w: F) -> F:
    """Li2(w) = sum of w**k / k**2 over k, for 0 at most w at most 1/2, where the series is accurate."""
    power = w
    total = w * 0.0
    for k in range(1, 40):
        total = total + power / (k * k)
        power = power * w
    return total


@kernel
def _li2_pair[F: fp](v: F, w: F) -> F:
    """Li2(v) for 0 at most v at most 1, given w = 1 - v exactly: the series for v at most 1/2, and the reflection
    pi**2/6 - log(v) log(w) - Li2(w) above it."""
    return math.where(
        v <= 0.5,
        _li2_small(v),
        1.6449340668482264 - math.where(w > 0.0, math.log(v) * math.log(w), 0.0) - _li2_small(w),
    )


@Unary
@operation
def spence[F: fp](z: F) -> F:
    """The dilogarithm on the real axis, the integral of log(t) / (1 - t) from 1 to z, which is Li2(1 - z): pi**2 / 6 at
    zero, zero at one, and NaN below zero and at infinity (scipy spence).

    Precise, measured on apple_m4 over a dense grid of float32 values: 4 ulp.
    """
    v = (z - 1.0) / z
    above = math.where(z == 1.0, 0.0, -_li2_pair(v, 1.0 / z) - 0.5 * math.log(z) * math.log(z))
    return math.where(
        (z < 0.0) or (z == math.inf),
        math.nan,
        math.where(
            z >= 1.0,
            above,
            math.where(
                z >= 0.5,
                _li2_small(1.0 - z),
                math.where(
                    z == 0.0, 1.6449340668482264, 1.6449340668482264 - math.log(1.0 - z) * math.log(z) - _li2_small(z)
                ),
            ),
        ),
    )
