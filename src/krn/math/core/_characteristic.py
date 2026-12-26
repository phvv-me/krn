import numpy as np

from ...runtime.api import Device
from ._base import Tensor, Vector, empty_like, fp, items, kernel, math
from ._characteristic_value import _characteristic_value


@kernel
def _mathieu_nodes[F: fp](index: Vector[F], base: F, special: F, shift_sign: F, n: F, q_max: F) -> Vector[F]:
    value_out = empty_like(index)
    for i in items(index):
        q = index[i]
        value = _characteristic_value(q, base, special, shift_sign, n)
        outside = q * 0.0 / (q * 0.0)
        value_out[i] = outside if math.abs(q) > q_max else value
    return value_out


def _characteristic(q, base: float, special: float, shift_sign: float, n: int, dtype: type, device) -> Tensor:
    with device or Device.current():
        values = np.asarray(q, dtype=dtype)
        index_max = 10 if dtype is np.float64 else 4
        q_max = 80.0 if n <= index_max else -1.0
        scalars = (dtype(base), dtype(special), dtype(shift_sign), dtype(n), dtype(q_max))
        return _mathieu_nodes(values, *scalars)
