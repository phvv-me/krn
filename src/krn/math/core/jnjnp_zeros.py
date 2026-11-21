import numpy as np

from ... import math
from ..._internals.operation import operation
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...runtime.api import default_device
from ...types.numbers.floating import fp
from ._bessel_zero import _bessel_zero
from ._settle_tolerance import _settle_tolerance
from .launch_rule import launch_rule


@operation
def _jnjnp_zero[F: fp](c: F, width: F, tol: F) -> F:
    """The zero of candidate c = pair * width + (k - 1), with pair = 2 order + kind: the k-th zero of J_order (kind 0)
    or of J_order' (kind 1). J_0' has the zeros of J_1, so its pair takes the J_1 family."""
    pair = math.floor(c / width)
    order = math.floor(pair * 0.5)
    derivative = pair - 2.0 * order
    k = c - pair * width + 1.0
    order_zero = order < 0.5
    eff_order = order + derivative * math.where(order_zero, order * 0.0 + 1.0, order * 0.0)
    family = math.where(derivative < 0.5, k * 0.0 + 3.0, math.where(order_zero, k * 0.0 + 3.0, k * 0.0 + 1.0))
    return _bessel_zero(k, eff_order, family, tol)


@kernel
def _jnjnp_nodes[F: fp](index: Vector[F], width: F, tol: F):
    z_out = empty_like(index)
    for i in items(index.shape[0]):
        z_out[i] = _jnjnp_zero(index[i], width, tol)
    return z_out


def jnjnp_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of J_n (t = 0) and of J_n' (t = 1) for every order n, ascending, with the order n and the
    serial number m (from 1; the origin is m = 0), as scipy.special.jnjnp_zeros(nt). The candidates come from the
    device; the merge orders them on the host. J_0' repeats the zeros of J_1, and a tie puts the J_n zero first."""
    count = 2 * (nt + 1) * nt
    found = launch_rule(_jnjnp_nodes, count, dtype, device, float(nt), _settle_tolerance(dtype)).numpy()
    pair = np.arange(count) // nt
    values = np.concatenate(([0.0], found)).astype(dtype)
    order = np.concatenate(([0], pair // 2))
    kind = np.concatenate(([1], pair % 2))
    serial = np.concatenate(([0], np.arange(count) % nt + 1))
    chosen = np.lexsort((kind, values))[:nt]
    target = default_device() if device is None else device
    return (
        target._upload(values[chosen]),
        target._upload(order[chosen].astype(np.int32)),
        target._upload(serial[chosen].astype(np.int32)),
        target._upload(kind[chosen].astype(np.int32)),
    )
