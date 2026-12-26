import numpy as np

from ...runtime.api import Device
from ._base import Tensor, Vector, empty_like, fp, items, kernel, math
from ._broadcast import _broadcast
from ._scalars import _scalars
from ._spheroidal_characteristic_value import _spheroidal_characteristic_value

CV_LIMITS: dict[type, tuple[int, int, float]] = {np.float64: (30, 10, 30.0), np.float32: (10, 8, 15.0)}


@kernel
def _cv_nodes[F: fp](c: Vector[F], k0: F, index: F, m: F, s: F, invalid: F, c_max: F) -> Vector[F]:
    value_out = empty_like(c)
    for i in items(c):
        c2 = c[i] * c[i]
        lam = _spheroidal_characteristic_value(c2, k0, index, m, s)
        outside = c[i] * 0.0 / (c[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(c[i]) > c_max)
        value_out[i] = outside if bad else lam
    return value_out


def _spheroidal_characteristic(m: int, n: int, c, s: float, dtype: type, device) -> Tensor:
    with device or Device.current():
        n_max, m_max, c_max = CV_LIMITS[dtype]
        (c_v,) = _broadcast(c, dtype=dtype)
        k0, index, m_f, s_f, _, _, invalid = _scalars(m, n, s, dtype, n_max, m_max)
        c_limit = dtype(c_max)
        return _cv_nodes(c_v, k0, index, m_f, s_f, invalid, c_limit)
