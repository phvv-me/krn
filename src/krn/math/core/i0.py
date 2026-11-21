from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._i0_series import _i0_series
from ._i0e_above_8 import _i0e_above_8


@Unary
@operation
def i0[F: fp](x: F) -> F:
    """The modified Bessel function of order 0, I0, even, one at zero, infinite from about 91, and NaN at
    infinity (scipy i0). e**|x| is split at 88, so float32 does not overflow before I0 does.

    Approximate, measured on apple_m4 over the float32 study sample: 2.1 ulp (neon 2.1).
    """
    ax = math.abs(x)
    series = _i0_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i0e_above_8(ax))
    value = math.where(ax <= 8.0, series, above)
    return math.where(ax == math.inf, math.nan, value)
