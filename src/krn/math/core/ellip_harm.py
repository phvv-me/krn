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
def _harm_nodes[F: fp](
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
    sign: F,
    invalid: F,
):
    value_out = empty_like(s)
    for i in items(s.shape[0]):
        h = h2[i]
        kk = k2[i]
        a = _lame_eigenvalue(h, kk, nu, e1, e2, qq, m, index)
        value = _lame_value(s[i], h, kk, nu, e1, e2, qq, m, a, sign, m_sign)
        outside = s[i] * 0.0 / (s[i] * 0.0)
        bad = (invalid > 0.5) or (h <= 0.0) or (h >= kk)
        value_out[i] = math.where(bad, outside, value)
    return value_out


def ellip_harm(
    h2, k2, n: int, p: int, s, signm: int = 1, signn: int = 1, dtype: type = np.float64, device=None
) -> Tensor:
    """The Lamé function E^p_n(s) at each element of the broadcast of h2, k2 and s, as scipy.special.ellip_harm(h2, k2,
    n, p, s, signm, signn), returned flat. NaN outside the validated region (module docstring)."""
    h2_v, k2_v, s_v = _broadcast(h2, k2, s, dtype=dtype)
    n_max = 17 if dtype is np.float64 else 8
    scalars = _lame_scalars(n, p, (signm, signn), n_max, dtype)
    nu, e1, e2, qq, m, index, m_sign, sign, invalid = scalars
    if device is None:
        return _harm_nodes(s_v, h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, sign, invalid)
    return _harm_nodes[device](s_v, h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, sign, invalid)
