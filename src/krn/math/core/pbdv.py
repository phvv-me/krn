"""The parabolic cylinder functions D_v and V_v and their derivatives, as scipy.special's pbdv(v, x) and pbvv(v, x),
for real v and real x.

D_v(x) = 2^(v/2) e^(-x^2/4) [sqrt(pi) M(-v/2, 1/2, x^2/2) / Gamma((1 - v)/2)
                             - sqrt(2 pi) x M((1 - v)/2, 3/2, x^2/2) / Gamma(-v/2)],
with M the Kummer function (hyp1f1), and D_v'(x) = x/2 D_v(x) - D_(v+1)(x). The Kummer form is exact for all x but
cancels for x > 0 large, where the decaying solution is small against the growing one; there D_v(x) is evaluated by its
asymptotic series e^(-x^2/4) x^v sum_s (-1)^s (-v)_(2s) / (s! (2 x^2)^s) (DLMF 12.9.1), above the switch point.

V_v(x) = [cos(pi v) D_v(x) - D_v(-x)] / (Gamma(v + 1) sin(pi v)), the closed form of scipy's pbvv (fitted to scipy at
several degrees and verified against mpmath), with V_v'(x) = [cos(pi v) D_v'(x) + D_v'(-x)] / (Gamma(v + 1) sin(pi v)).
It is 0/0 at integer v and ill-conditioned near it, so pbvv is NaN where |sin(pi v)| is below a bound.

Reference: the tests compare against mpmath (pcfd) at 40 digits, not against scipy alone. scipy's pbdv is wrong at
some points: at v = 6.3, x = -6 it is 4e-2 off, where krn's D_v is 3e-16 off mpmath.

Measured against mpmath, float64 (neon): pbdv worst relative error 1.9e-10 over v in [-2.5, 8] and |x| <= 16;
pbvv 7e-14 over the same v and |x| <= 16. float32: pbdv 2.9e-6 (value) and 5.6e-6 (slope) over 0 <= v <= 8 and
|x| <= 12; pbvv 6.7e-6 over the same range. Outside these regions the result is NaN.

pbvv at large |x| had one cause, now fixed: cos(pi v) at a half-integer v is exactly zero, but in floating point it is
about 6e-17, and that residue multiplied the exponentially large D_v(x) for x < 0 (7e5 at v = 4.5, x = -16 before the
fix). The half-integer cosine is now exactly zero."""

import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._pcf_bounds import _pcf_bounds
from ._pcf_point import _pcf_point


@kernel
def _pbdv_nodes[F: fp](index: Vector[F], v: F, x_switch: F, x_max: F, v_min: F, v_max: F):
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        x = index[i]
        value, slope = _pcf_point(v, x, x_switch)
        outside = x * 0.0 / (x * 0.0)
        invalid = (math.abs(x) > x_max) or (v < v_min) or (v > v_max)
        value_out[i] = math.where(invalid, outside, value)
        slope_out[i] = math.where(invalid, outside, slope)
    return value_out, slope_out


def pbdv(v: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """D_v(x) and D_v'(x) at each x of an array, as scipy.special.pbdv(v, x), for real v. Validated region, measured
    against mpmath (reference: mpmath pcfd; scipy.special.pbdv is inaccurate there, 4e-2 off at v = 6.3, x = -6):
    float64 for -2.5 <= v <= 8 and |x| <= 16, float32 for 0 <= v <= 8 and |x| <= 12. Outside: NaN."""
    values = np.asarray(x, dtype=dtype)
    order = dtype(v)
    switch, x_max, v_min, v_max = _pcf_bounds(dtype)
    if device is None:
        return _pbdv_nodes(values, order, switch, x_max, v_min, v_max)
    return _pbdv_nodes[device](values, order, switch, x_max, v_min, v_max)
