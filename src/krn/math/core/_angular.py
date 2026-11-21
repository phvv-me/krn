from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...types.numbers.floating import fp
from ._angular_at import _angular_at
from ._scalars import _scalars
from ._spheroidal_broadcast import _broadcast
from ._spheroidal_characteristic_value import _characteristic_value
from ._spheroidal_constants import ANG_LIMITS


@kernel
def _angular_nodes[F: fp](x: Vector[F], c: Vector[F], k0: F, index: F, m: F, s: F, a_even: F, a_odd: F, invalid: F):
    value_out = empty_like(x)
    slope_out = empty_like(x)
    for i in items(x.shape[0]):
        c2 = c[i] * c[i]
        lam = _characteristic_value(c2, k0, index, m, s)
        value, slope = _angular_at(x[i], c2, s, m, lam, a_even, a_odd)
        outside = x[i] * 0.0 / (x[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(x[i]) > 0.9) or (math.abs(c[i]) > 10.0)
        value_out[i] = math.where(bad, outside, value)
        slope_out[i] = math.where(bad, outside, slope)
    return value_out, slope_out


def _angular(m, n, c, x, s, dtype, device):
    c_v, x_v = _broadcast(c, x, dtype=dtype)
    n_max, m_max = ANG_LIMITS[dtype]
    k0, index, m_f, s_f, a_even, a_odd, invalid = _scalars(m, n, s, dtype, n_max, m_max)
    if device is None:
        return _angular_nodes(x_v, c_v, k0, index, m_f, s_f, a_even, a_odd, invalid)
    return _angular_nodes[device](x_v, c_v, k0, index, m_f, s_f, a_even, a_odd, invalid)
