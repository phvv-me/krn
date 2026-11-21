"""Modified Bessel functions of the first kind of orders 0 and 1 (i0, i0e, i1, i1e) of scipy.special, composed in plain
krn code: positive power series on [0, 8], Cephes' Chebyshev fits of the scaled functions above 8, and the unscaled
value rebuilt by e**|x|. Each keeps scipy's special cases."""

from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._i0_series import _i0_series
from ._i0e_above_8 import _i0e_above_8


@Unary
@operation
def i0e[F: fp](x: F) -> F:
    """The modified Bessel function of order 0, scaled by e**-|x|: even, one at zero, zero at infinity (scipy i0e).

    Approximate, measured on apple_m4 over the float32 study sample: 4.0 ulp (neon 2.5).
    """
    ax = math.abs(x)
    small = math.exp(-ax) * _i0_series(ax)
    large = _i0e_above_8(ax)
    value = math.where(ax <= 8.0, small, large)
    return math.where(ax == math.inf, 0.0, value)
