import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._characteristic_value import _characteristic_value


@kernel
def _mathieu_nodes[F: fp](index: Vector[F], base: F, special: F, shift_sign: F, n: F, q_max: F):
    value_out = empty_like(index)
    for i in items(index.shape[0]):
        q = index[i]
        value = _characteristic_value(q, base, special, shift_sign, n)
        outside = q * 0.0 / (q * 0.0)
        value_out[i] = math.where(math.abs(q) > q_max, outside, value)
    return value_out


def _characteristic(q, base: float, special: float, shift_sign: float, n: int, dtype: type, device) -> Tensor:
    values = np.asarray(q, dtype=dtype)
    index_max = 10 if dtype is np.float64 else 4
    q_max = 80.0 if n <= index_max else -1.0
    scalars = (dtype(base), dtype(special), dtype(shift_sign), dtype(n), dtype(q_max))
    if device is None:
        return _mathieu_nodes(values, *scalars)
    return _mathieu_nodes[device](values, *scalars)
