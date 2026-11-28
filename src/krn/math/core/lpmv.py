import numpy as np

from ... import math
from ..._internals.operation import operation
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types import i32
from ...types.numbers.floating import fp


@operation
def _lpmv_value[F: fp](m: i32 | int, order: F, v: F, x: F) -> F:
    """P_v^m(x) by the series above, with 200 terms. The integer m is static and drives the prefactor loop; order is
    the same m as a float, for the arithmetic of the series."""
    z = (1.0 - x) * 0.5
    prefactor = x * 0.0 + 1.0
    root = math.sqrt(1.0 - x * x)
    count = x * 0.0
    for _ in range(m):
        prefactor = prefactor * (0.5 * (count - v) * (count + v + 1.0) / (count + 1.0)) * root
        count = count + 1.0
    term = x * 0.0 + 1.0
    total = term
    for k in range(200):
        step = x * 0.0 + k
        term = term * (order - v + step) * (order + v + 1.0 + step) / ((order + 1.0 + step) * (step + 1.0)) * z
        total = total + term
    return prefactor * total


@kernel
def _lpmv_nodes[F: fp](index: Vector[F], m: i32 | int, order: F, v: F, x_min: F, v_max: F):
    value_out = empty_like(index)
    for i in items(index.shape[0]):
        x = index[i]
        value = _lpmv_value(m, order, v, x)
        outside = x * 0.0 / (x * 0.0)
        value_out[i] = math.where(x < x_min, outside, math.where(v > v_max, outside, value))
    return value_out


def lpmv(m: int, v: float, x, dtype: type = np.float64, device=None) -> Tensor:
    """The associated Legendre function P_v^m(x) at each x of an array, as scipy.special.lpmv(m, v, x) with the
    Condon-Shortley phase, for integer m >= 0 and real v. Validated region: float64 for x in [-0.7, 1] and v <= 12.5,
    float32 for x in [0.9, 1] and v <= 10 (module docstring). Outside the validated region the result is NaN, not a
    value; x outside [-1, 1] is NaN too. scipy's values there are not reproduced."""
    if m < 0:
        raise ValueError(f"lpmv needs an order m >= 0, got m = {m}")
    values = np.asarray(x, dtype=dtype)
    order, degree = dtype(m), dtype(v)
    x_min, v_max = (-0.7, 12.5) if dtype is np.float64 else (0.9, 10.0)
    if device is None:
        return _lpmv_nodes(values, m, order, degree, dtype(x_min), dtype(v_max))
    return _lpmv_nodes[device](values, m, order, degree, dtype(x_min), dtype(v_max))
