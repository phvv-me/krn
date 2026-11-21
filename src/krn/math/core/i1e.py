from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._i1_series import _i1_series
from ._i1e_above_8 import _i1e_above_8


@Unary
@operation
def i1e[F: fp](x: F) -> F:
    """The modified Bessel function of order 1, scaled by e**-|x|: odd, zero at zero and at infinity (scipy i1e).

    Approximate, measured on apple_m4 over the float32 study sample: 3.3 ulp (neon 2.6).
    """
    ax = math.abs(x)
    small = math.exp(-ax) * _i1_series(ax)
    large = _i1e_above_8(ax)
    value = math.where(ax == math.inf, 0.0, math.where(ax <= 8.0, small, large))
    return math.where(x < 0.0, -value, value)
