from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, f64
from ._exp_double import _exp_double


@kernel
def _sinh_cosh_wide[F: f32](x: F) -> tuple[f64, f64]:
    """The hyperbolic sine and cosine of an f32, in f64, with no call and no branch, for a size up to 700.

    Both are halves of e**|x| and its inverse, from one f64 kernel. Below 0.3 the difference of the 2 would cancel
    the digits that kernel has, so the sine is its odd series through x**9 there. Each rounds to f32 within 0.51
    places."""
    d = x.to(f64)
    up = _exp_double(math.abs(d))
    down = 1.0 / up
    s = d * d
    low = math.fma(s, 2.7557319223985893e-06, 0.0001984126984126984, s, 0.008333333333333333)
    near = math.fma(d * s, math.fma(low, s, 0.16666666666666666), d)
    far = math.copysign(0.5 * (up - down), d)
    return math.where(math.abs(d) < 0.3, near, far), 0.5 * (up + down)
