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
