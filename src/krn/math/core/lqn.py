import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._q_degree_pair import _q_degree_pair
from .launch_rule import launch_rule


@kernel
def _lqn_nodes[F: fp](index: Vector[F], x: F):
    q_out = empty_like(index)
    qd_out = empty_like(index)
    for i in items(index.shape[0]):
        k = index[i]
        q, q_prev = _q_degree_pair(k, x, index.shape[0])
        qd = math.where(k < 0.5, 1.0 / (1.0 - x * x), k * (x * q - q_prev) / (x * x - 1.0))
        q_out[i] = q
        qd_out[i] = qd
    return q_out, qd_out


def lqn(n: int, z: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The values and derivatives of Q_0 to Q_n at real z in (-1, 1), as scipy.special.lqn(n, z): two arrays of length
    n + 1. Q_0 = atanh(z) and the recurrence in the degree; NaN outside (-1, 1)."""
    if n < 0:
        raise ValueError(f"lqn needs an order n >= 0, got n = {n}")
    return launch_rule(_lqn_nodes, n + 1, dtype, device, float(z))
