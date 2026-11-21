import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._scalars import _scalars
from ._spheroidal_broadcast import _broadcast
from ._spheroidal_characteristic_value import _characteristic_value

# The validated limits (module docstring) per dtype: (max n, max m, max |c|) for the characteristic values and
# (max n, max m) for the angular functions.
CV_LIMITS: dict[type, tuple[int, int, float]] = {np.float64: (30, 10, 30.0), np.float32: (10, 8, 15.0)}


@kernel
def _cv_nodes[F: fp](c: Vector[F], k0: F, index: F, m: F, s: F, invalid: F, c_max: F):
    value_out = empty_like(c)
    for i in items(c.shape[0]):
        c2 = c[i] * c[i]
        lam = _characteristic_value(c2, k0, index, m, s)
        outside = c[i] * 0.0 / (c[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(c[i]) > c_max)
        value_out[i] = math.where(bad, outside, lam)
    return value_out


def _characteristic(m: int, n: int, c, s: float, dtype: type, device) -> Tensor:
    n_max, m_max, c_max = CV_LIMITS[dtype]
    (c_v,) = _broadcast(c, dtype=dtype)
    k0, index, m_f, s_f, _, _, invalid = _scalars(m, n, s, dtype, n_max, m_max)
    c_limit = dtype(c_max)
    if device is None:
        return _cv_nodes(c_v, k0, index, m_f, s_f, invalid, c_limit)
    return _cv_nodes[device](c_v, k0, index, m_f, s_f, invalid, c_limit)
