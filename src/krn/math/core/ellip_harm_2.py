import numpy as np

from ... import math
from ..._internals.operation import operation
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._broadcast import _broadcast
from ._lame_eigenvalue import _lame_eigenvalue
from ._lame_scalars import _lame_scalars
from ._lame_value import _lame_value


@operation
def _legendre_pair[F: fp](x: F) -> tuple[F, F]:
    """P_32(x) and P_31(x) by the three-term recurrence."""
    p_prev = x * 0.0 + 1.0
    p_cur = x
    for k in range(2, 33):
        kf = x * 0.0 + k
        p_next = ((2.0 * kf - 1.0) * x * p_cur - (kf - 1.0) * p_prev) / kf
        p_prev = p_cur
        p_cur = p_next
    return p_cur, p_prev


@operation
def _gauss_legendre_node[F: fp](g: F) -> tuple[F, F]:
    """The g-th positive node x of the 32-point Gauss-Legendre rule (g = 0 is the largest) and its weight, by 8
    Newton steps on P_32 from the Tricomi guess, with w = 2 / ((1 - x^2) P_32'(x)^2) and
    P_32' = 32 (x P_32 - P_31) / (x^2 - 1)."""
    x = math.cos(math.pi * (g + 0.75) / 32.5)
    for _ in range(8):
        p_cur, p_prev = _legendre_pair(x)
        derivative = 32.0 * (x * p_cur - p_prev) / (x * x - 1.0)
        x = x - p_cur / derivative
    p_cur, p_prev = _legendre_pair(x)
    derivative = 32.0 * (x * p_cur - p_prev) / (x * x - 1.0)
    return x, 2.0 / ((1.0 - x * x) * derivative * derivative)


@operation
def _harm2_integrand[F: fp](theta: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F, a: F, m_sign: F) -> F:
    """1 / (E(k / sin theta)^2 sqrt(1 - (h2 / k2) sin^2 theta)), the integrand of ellip_harm_2 in the variable theta."""
    sn = math.sin(theta)
    sigma = math.sqrt(k2) / sn
    value = _lame_value(sigma, h2, k2, nu, e1, e2, qq, m, a, theta * 0.0 + 1.0, m_sign)
    return 1.0 / (value * value * math.sqrt(1.0 - (h2 / k2) * sn * sn))


@kernel
def _harm2_nodes[F: fp](
    s: Vector[F],
    h2: Vector[F],
    k2: Vector[F],
    nu: F,
    e1: F,
    e2: F,
    qq: F,
    m: F,
    index: F,
    m_sign: F,
    two_n: F,
    invalid: F,
):
    value_out = empty_like(s)
    for i in items(s.shape[0]):
        h = h2[i]
        kk = k2[i]
        x = s[i]
        a = _lame_eigenvalue(h, kk, nu, e1, e2, qq, m, index)
        at_s = _lame_value(x, h, kk, nu, e1, e2, qq, m, a, x * 0.0 + 1.0, m_sign)
        half = 0.5 * math.asin(math.sqrt(kk) / x)
        total = x * 0.0
        for g in range(16):
            node, weight = _gauss_legendre_node(x * 0.0 + g)
            upper = _harm2_integrand(half * (1.0 + node), h, kk, nu, e1, e2, qq, m, a, m_sign)
            lower = _harm2_integrand(half * (1.0 - node), h, kk, nu, e1, e2, qq, m, a, m_sign)
            total = total + weight * (upper + lower)
        integral = half * total / math.sqrt(kk)
        outside = x * 0.0 / (x * 0.0)
        bad = (invalid > 0.5) or (h <= 0.0) or (h >= kk) or (x * x <= kk)
        value_out[i] = math.where(bad, outside, two_n * at_s * integral)
    return value_out


def ellip_harm_2(h2, k2, n: int, p: int, s, dtype: type = np.float64, device=None) -> Tensor:
    """The Lamé function of the second kind F^p_n(s) at each element of the broadcast of h2, k2 and s, as
    scipy.special.ellip_harm_2(h2, k2, n, p, s), returned flat. NaN outside the validated region (module docstring)."""
    h2_v, k2_v, s_v = _broadcast(h2, k2, s, dtype=dtype)
    n_max = 8 if dtype is np.float64 else 6
    nu, e1, e2, qq, m, index, m_sign, _, invalid = _lame_scalars(n, p, (1, 1), n_max, dtype)
    two_n = dtype(2 * n + 1)
    if device is None:
        return _harm2_nodes(s_v, h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, two_n, invalid)
    return _harm2_nodes[device](s_v, h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, two_n, invalid)
