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
def _pbvv_nodes[F: fp](index: Vector[F], v: F, x_switch: F, x_max: F, v_min: F, v_max: F, sine_min: F):
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        x = index[i]
        direct, direct_slope = _pcf_point(v, x, x_switch)
        mirror, mirror_slope = _pcf_point(v, -x, x_switch)
        sine = math.sin(3.141592653589793 * v)
        twice = 2.0 * v
        whole = math.floor(twice)
        half_odd = (twice == whole) and (whole - 2.0 * math.floor(whole * 0.5) == 1.0)
        cosine = math.where(half_odd, v * 0.0, math.cos(3.141592653589793 * v))
        scale = 1.0 / (math.gamma(v + 1.0) * sine)
        value = scale * (cosine * direct - mirror)
        slope = scale * (cosine * direct_slope + mirror_slope)
        outside = x * 0.0 / (x * 0.0)
        invalid = (math.abs(x) > x_max) or (v < v_min) or (v > v_max) or (math.abs(sine) < sine_min)
        value_out[i] = math.where(invalid, outside, value)
        slope_out[i] = math.where(invalid, outside, slope)
    return value_out, slope_out


def pbvv(v: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """V_v(x) and V_v'(x) at each x of an array, as scipy.special.pbvv(v, x), for real v. Validated for |x| <= 16 in
    float64 and |x| <= 12 in float32 (the same as pbdv), with the v range of pbdv, and NaN where |sin(pi v)| < 0.05
    (integer v and points near it). Measured against mpmath (module docstring)."""
    values = np.asarray(x, dtype=dtype)
    order = dtype(v)
    switch, x_max, v_min, v_max = _pcf_bounds(dtype)
    sine_min = dtype(0.05)
    if device is None:
        return _pbvv_nodes(values, order, switch, x_max, v_min, v_max, sine_min)
    return _pbvv_nodes[device](values, order, switch, x_max, v_min, v_max, sine_min)
