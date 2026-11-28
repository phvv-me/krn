import numpy as np

from ... import math
from ..._internals.operation import operation
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...types.numbers.floating import fp
from ._characteristic_value import _characteristic_value


@operation
def _periodic_at[F: fp](x: F, q: F, base: F, special: F, shift_sign: F, n: F, sine: F) -> tuple[F, F]:
    """The periodic function (sine = 0: cosine basis, sine = 1: sine basis) and its derivative with respect to x
    (radians) at x, for the eigenvalue of the family, from the two-sided recurrence matched at basis index n,
    normalised to the integral of pi over [0, 2 pi], with the dominant coefficient positive."""
    lam = _characteristic_value(q, base, special, shift_sign, n)
    shift = shift_sign * q
    root_two = 0.7071067811865476
    sqrt_two = 1.4142135623730951
    value_f = x * 0.0
    slope_f = x * 0.0
    norm_f = x * 0.0
    f_at_n = x * 0.0
    v_prev = x * 0.0
    v = x * 0.0 + 1.0
    for j in range(80):
        kf = x * 0.0 + j
        angle = (base + 2.0 * kf) * x
        basis = math.sin(angle) if sine > 0.5 else math.cos(angle)
        basis_slope = (base + 2.0 * kf) * math.cos(angle) if sine > 0.5 else -(base + 2.0 * kf) * math.sin(angle)
        inside = x * 0.0 + 1.0 if kf < n + 0.5 else x * 0.0
        constant_term = x * 0.0 + root_two if (kf < 0.5) and (special > 0.5) else x * 0.0 + 1.0
        value_f = value_f + inside * v * constant_term * basis
        slope_f = slope_f + inside * v * constant_term * basis_slope
        norm_f = norm_f + inside * v * v
        f_at_n = v if kf == n else f_at_n
        diagonal = (base + 2.0 * kf) * (base + 2.0 * kf) + (shift if kf < 0.5 else x * 0.0) - lam
        link_here = q * (x * 0.0 + sqrt_two if (kf < 0.5) and (special > 0.5) else x * 0.0 + 1.0)
        link_prev = q * (x * 0.0 + sqrt_two if (kf > 0.5) and (kf < 1.5) and (special > 0.5) else x * 0.0 + 1.0)
        advance = x * 0.0 + 1.0 if kf < n - 0.5 else x * 0.0
        v_next = -(diagonal * v + link_prev * v_prev) / link_here
        v_prev = v if advance > 0.5 else v_prev
        v = v_next if advance > 0.5 else v
        grown = math.abs(v) > 1e10
        rescale = x * 0.0 + 1e-10 if grown else x * 0.0 + 1.0
        v = v * rescale
        v_prev = v_prev * rescale
        value_f = value_f * rescale
        slope_f = slope_f * rescale
        norm_f = norm_f * rescale * rescale
        f_at_n = f_at_n * rescale
    value_b = x * 0.0
    slope_b = x * 0.0
    norm_b = x * 0.0
    b_at_n = x * 0.0
    v_next = x * 0.0
    v = x * 0.0 + 1.0
    for j in range(80):
        kb = x * 0.0 + (79 - j)
        angle = (base + 2.0 * kb) * x
        basis = math.sin(angle) if sine > 0.5 else math.cos(angle)
        basis_slope = (base + 2.0 * kb) * math.cos(angle) if sine > 0.5 else -(base + 2.0 * kb) * math.sin(angle)
        outside = x * 0.0 + 1.0 if kb > n + 0.5 else x * 0.0
        constant_term = x * 0.0 + root_two if (kb < 0.5) and (special > 0.5) else x * 0.0 + 1.0
        value_b = value_b + outside * v * constant_term * basis
        slope_b = slope_b + outside * v * constant_term * basis_slope
        norm_b = norm_b + outside * v * v
        b_at_n = v if kb == n else b_at_n
        diagonal = (base + 2.0 * kb) * (base + 2.0 * kb) + (shift if kb < 0.5 else x * 0.0) - lam
        link_here = q * (x * 0.0 + sqrt_two if (kb < 0.5) and (special > 0.5) else x * 0.0 + 1.0)
        link_prev = q * (x * 0.0 + sqrt_two if (kb > 0.5) and (kb < 1.5) and (special > 0.5) else x * 0.0 + 1.0)
        advance = x * 0.0 + 1.0 if kb > n + 0.5 else x * 0.0
        v_back = -(diagonal * v + link_here * v_next) / link_prev
        v_next = v if advance > 0.5 else v_next
        v = v_back if advance > 0.5 else v
        grown = math.abs(v) > 1e10
        rescale = x * 0.0 + 1e-10 if grown else x * 0.0 + 1.0
        v = v * rescale
        v_next = v_next * rescale
        value_b = value_b * rescale
        slope_b = slope_b * rescale
        norm_b = norm_b * rescale * rescale
        b_at_n = b_at_n * rescale
    ratio = f_at_n / (x * 0.0 + 1e-30 if b_at_n == 0.0 else b_at_n)
    value = value_f + ratio * value_b
    slope = slope_f + ratio * slope_b
    norm = norm_f + ratio * ratio * norm_b
    scale = (x * 0.0 - 1.0 if f_at_n < 0.0 else x * 0.0 + 1.0) / math.sqrt(norm)
    return value * scale, slope * scale


@kernel
def _periodic_nodes[F: fp](index: Vector[F], q: F, base: F, special: F, shift_sign: F, n: F, sine: F, q_max: F):
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        value, slope = _periodic_at(index[i], q, base, special, shift_sign, n, sine)
        outside = index[i] * 0.0 / (index[i] * 0.0)
        invalid = math.abs(q) > q_max
        value_out[i] = outside if invalid else value
        slope_out[i] = outside if invalid else slope
    return value_out, slope_out


def _periodic(
    x, q: float, base: float, special: float, shift_sign: float, n: int, sine: float, m: int, dtype: type, device
):
    values = np.asarray(x, dtype=dtype)
    q_low, m_max = (0.1, 10) if dtype is np.float64 else (1.0, 8)
    q_max = 20.0 if (m <= m_max and q_low <= q <= 20.0) else -1.0
    scalars = (dtype(q), dtype(base), dtype(special), dtype(shift_sign), dtype(n), dtype(sine), dtype(q_max))
    if device is None:
        return _periodic_nodes(values, *scalars)
    return _periodic_nodes[device](values, *scalars)
