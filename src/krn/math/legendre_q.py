"""The Legendre functions of the second kind on the cut, for real x in (-1, 1): Q_n(x) as scipy.special.lqn, and
Q_n^mu(x) as scipy.special.lqmn in the Ferrers form (with scipy's sign convention). Q_0 = (1/2) log((1 + x) / (1 - x)),
the three-term recurrence in the degree is stable on (-1, 1), and the orders follow from Q_n^0 and Q_n^1 by the
recurrence in mu. The derivatives come from (1 - x^2) Q' = (mu - n - 1) Q_(n+1)^mu + (n + 1) x Q_n^mu. Outside (-1, 1)
the values are NaN."""

import numpy as np

from krn import math
from krn._internals.operation import operation
from krn.frontend.iteration import items
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector, empty_like
from krn.frontend.tensor import Tensor
from krn.math.roots import launch_rule
from krn.types.numbers.floating import fp


@operation
def _q_degree_pair[F: fp](k: F, x: F, count: int) -> tuple[F, F]:
    """Q_k(x) and Q_(k-1)(x) for the degree k (a float), by the recurrence (j + 1) Q_(j+1) = (2j + 1) x Q_j - j Q_(j-1),
    run for count steps and frozen once it reaches k. The step from degree 0 carries the constant term of Q_1 =
    x Q_0 - 1, which the recurrence's j Q_(j-1) term does not supply; Q_(-1) is taken as 0."""
    previous = x * 0.0
    current = 0.5 * math.log((1.0 + x) / (1.0 - x))
    for j in range(count):
        step = x * 0.0 + j
        following = (2.0 * step + 1.0) * x * current - step * previous - math.where(step < 0.5, x * 0.0 + 1.0, x * 0.0)
        following = following / (step + 1.0)
        advance = step < k
        previous = math.where(advance, current, previous)
        current = math.where(advance, following, current)
    return current, previous


@operation
def _q_first_order[F: fp](k: F, q_k: F, q_km1: F, x: F) -> F:
    """Q_k^1(x) = k (x Q_k - Q_(k-1)) / sqrt(1 - x^2), with Q_0^1 = -1 / sqrt(1 - x^2) (Ferrers, scipy's sign)."""
    root = math.sqrt(1.0 - x * x)
    return math.where(k < 0.5, -1.0 / root, k * (x * q_k - q_km1) / root)


@operation
def _q_order_chain[F: fp](mu: F, k: F, q_k: F, q_k1: F, x: F, count: int) -> F:
    """Q_k^mu(x) from Q_k^0 = q_k and Q_k^1 = q_k1, by the recurrence in the order (Ferrers, DLMF 14.10.6):
    Q^(t+2) = -2 (t + 1) x / sqrt(1 - x^2) Q^(t+1) - (k - t) (k + t + 1) Q^t, run for count steps and frozen at mu."""
    root = math.sqrt(1.0 - x * x)
    below = q_k
    above = q_k1
    for t in range(count):
        step = x * 0.0 + t
        following = -2.0 * (step + 1.0) * x * above / root - (k - step) * (k + step + 1.0) * below
        advance = step < mu - 1.0
        below = math.where(advance, above, below)
        above = math.where(advance, following, above)
    return math.where(mu < 0.5, q_k, above)


@operation
def _q_order_and_derivative[F: fp](mu: F, k: F, x: F, count: int) -> tuple[F, F]:
    """Q_k^mu(x) and its derivative in x, from the degree pairs at k and k + 1 (the derivative identity needs k + 1)."""
    q_k1, q_k = _q_degree_pair(k + 1.0, x, count)
    _, q_km1 = _q_degree_pair(k, x, count)
    value = _q_order_chain(mu, k, q_k, _q_first_order(k, q_k, q_km1, x), x, count)
    above = _q_order_chain(mu, k + 1.0, q_k1, _q_first_order(k + 1.0, q_k1, q_k, x), x, count)
    derivative = ((mu - k - 1.0) * above + (k + 1.0) * x * value) / (1.0 - x * x)
    return value, derivative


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


@kernel
def _lqmn_nodes[F: fp](index: Vector[F], x: F, width: F):
    q_out = empty_like(index)
    qd_out = empty_like(index)
    for i in items(index.shape[0]):
        mu = math.floor(index[i] / width)
        k = index[i] - mu * width
        q, qd = _q_order_and_derivative(mu, k, x, index.shape[0])
        q_out[i] = q
        qd_out[i] = qd
    return q_out, qd_out


def lqn(n: int, z: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The values and derivatives of Q_0 to Q_n at real z in (-1, 1), as scipy.special.lqn(n, z): two arrays of length
    n + 1. Q_0 = atanh(z) and the recurrence in the degree; NaN outside (-1, 1)."""
    if n < 0:
        raise ValueError(f"lqn needs an order n >= 0, got n = {n}")
    return launch_rule(_lqn_nodes, n + 1, dtype, device, float(z))


def lqmn(m: int, n: int, z: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The values and derivatives of Q_nu^mu for mu = 0 to m and nu = 0 to n at real z in (-1, 1), as scipy.special.lqmn
    (m, n, z), except the shape: krn returns row-major flat arrays of length (m + 1) (n + 1), so element (mu, nu) is at
    mu (n + 1) + nu. NaN outside (-1, 1)."""
    if m < 0 or n < 0:
        raise ValueError(f"lqmn needs orders m >= 0 and n >= 0, got m = {m}, n = {n}")
    return launch_rule(_lqmn_nodes, (m + 1) * (n + 1), dtype, device, float(z), float(n + 1))
