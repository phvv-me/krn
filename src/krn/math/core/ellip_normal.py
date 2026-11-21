import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._broadcast import _broadcast
from ._lame_eigenvalue import _lame_eigenvalue
from ._lame_scalars import _lame_scalars
from ._lame_value import _lame_value


@kernel
def _normal_nodes[F: fp](
    h2: Vector[F], k2: Vector[F], nu: F, e1: F, e2: F, qq: F, m: F, index: F, m_sign: F, invalid: F
):
    gamma_out = empty_like(h2)
    for i in items(h2.shape[0]):
        h = h2[i]
        kk = k2[i]
        a = _lame_eigenvalue(h, kk, nu, e1, e2, qq, m, index)
        one = h * 0.0 + 1.0
        diff = kk - h
        total = h * 0.0
        for j in range(32):
            theta = math.pi / 64.0 * (h * 0.0 + j + 0.5)
            x = math.sqrt(h) * math.sin(theta)
            x_value = _lame_value(x, h, kk, nu, e1, e2, qq, m, a, one, m_sign)
            inner = h * 0.0
            for k in range(32):
                phi = math.pi / 64.0 * (h * 0.0 + k + 0.5)
                sn = math.sin(phi)
                y = math.sqrt(h + diff * sn * sn)
                y_value = _lame_value(y, h, kk, nu, e1, e2, qq, m, a, one, m_sign)
                inner = inner + (y * y - x * x) * y_value * y_value / y
            total = total + x_value * x_value * inner / math.sqrt(kk - x * x)
        gamma = 8.0 * (math.pi / 64.0) * (math.pi / 64.0) * total
        outside = h * 0.0 / (h * 0.0)
        bad = (invalid > 0.5) or (h <= 0.0) or (kk < 1.5 * h) or (kk > 10.0 * h)
        gamma_out[i] = math.where(bad, outside, gamma)
    return gamma_out


def ellip_normal(h2, k2, n: int, p: int, dtype: type = np.float64, device=None) -> Tensor:
    """The normalisation constant gamma^p_n at each element of the broadcast of h2 and k2, as
    scipy.special.ellip_normal(h2, k2, n, p), returned flat. NaN outside the validated region (module docstring)."""
    h2_v, k2_v = _broadcast(h2, k2, dtype=dtype)
    n_max = 8 if dtype is np.float64 else 5
    nu, e1, e2, qq, m, index, m_sign, _, invalid = _lame_scalars(n, p, (1, 1), n_max, dtype)
    if device is None:
        return _normal_nodes(h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, invalid)
    return _normal_nodes[device](h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, invalid)
