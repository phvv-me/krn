from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f64
from ._exp_f64_lanes import _exp_f64_lanes


@kernel
def _sinh_cosh_f64_lanes[D: f64](x: D) -> tuple[f64, f64]:
    """The hyperbolic sine and cosine in f64 with no call and no branch, from one exponential, up to a size of 700.

    Both are halves of e**|x| and its inverse. Below 1 the difference of the 2 would cancel digits the exponential
    does not have, so the sine is its odd series through x**17 there."""
    up = _exp_f64_lanes(math.abs(x))
    down = 1.0 / up
    s = x * x
    a = math.fma(s, 2.8114572543455206e-15, 7.647163731819816e-13, s, 1.6059043836821613e-10)
    b = math.fma(a, s, 2.505210838544172e-08, s, 2.7557319223985893e-06, s, 0.0001984126984126984)
    near = math.fma(x * s, math.fma(b, s, 0.008333333333333333, s, 0.16666666666666666), x)
    far = math.copysign(0.5 * (up - down), x)
    return math.where(math.abs(x) < 1.0, near, far), 0.5 * (up + down)
