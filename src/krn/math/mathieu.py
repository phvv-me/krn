"""The Mathieu characteristic values a_m(q), b_m(q) and the periodic Mathieu functions cem(m, q, x) and sem(m, q, x), as
scipy.special.mathieu_a, mathieu_b, mathieu_cem and mathieu_sem, for real q. The Fourier coefficients of the periodic
solutions satisfy a symmetric tridiagonal eigenproblem: with the basis cos((base + 2k) x) (even functions) or
sin((base + 2k) x) (odd functions), the diagonal is (base + 2k)^2, the off-diagonal is q, the first link of the cosine
basis with base 0 is sqrt(2) q, and the first diagonal entry of the odd bases (base 1) is shifted by +q (cosine) or -q
(sine), from 2 q cos(2x) cos(x) = q (cos 3x + cos x). The characteristic value is the (n + 1)-th smallest eigenvalue:
a_(2n) and a_(2n+1) from the cosine bases (base 0 and 1), b_(2n+2) and b_(2n+1) from the sine bases (base 2 and 1).

The eigenvalue is found by bisection on the Sturm count of the truncated matrix of 80 basis functions. The eigenvector
is the two-sided minimal solution: the forward recurrence from basis index 0 up to the matching index n, and the
backward recurrence from the top of the truncation down to n. Each runs in the direction where the wanted solution is
dominant, and the backward part is scaled to match at n. Both passes rescale as they grow and accumulate the function,
its derivative and the normalisation in one pass. The coefficient of the constant term of the cosine base-0 basis is the
eigenvector entry divided by sqrt(2). Normalisation is scipy's: the integral over [0, 2 pi] of the square is pi, and the
dominant coefficient is positive. The derivative is with respect to the argument in radians, as scipy returns it.

Validated region, measured against scipy (scipy is the independent implementation; mpmath has no Mathieu functions in
this installation, so the characteristic values are also checked against an independent 30-digit eigenvalue
computation of the same matrix). float64: characteristic values to 4e-16 for q <= 80 and index n <= 10 (m <= 21);
cem and sem to 1e-12 for m <= 10 and 0.1 <= q <= 20. float32: characteristic values to 2e-7 for m <= 8 (n <= 4) and
q <= 80; cem and sem to 6e-6 for m <= 8 and 1 <= q <= 20. NaN outside these regions. The one-sided recurrence measured
5e-9 at m = 7, q = 0.1; the two-sided one is the implementation here. cem and sem at q = 50 fail for m >= 5 (a sign at
the dominant coefficient), so q is limited to 20."""

import numpy as np

from krn import math
from krn._internals.operation import operation
from krn.frontend.iteration import items
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector, empty_like
from krn.frontend.tensor import Tensor
from krn.types.numbers.floating import fp


@operation
def _sturm_below[F: fp](lam: F, q: F, base: F, special: F, shift: F) -> F:
    """The number of eigenvalues of the 80 x 80 truncated tridiagonal matrix below lam, as the count of negative pivots
    of the LDL^T factorization of the shifted matrix. The first link is 2 q^2 (not q^2) when special = 1; the first
    diagonal entry is shifted by shift (= +q or -q for the odd bases, 0 otherwise)."""
    count = q * 0.0
    pivot = q * 0.0 + 1.0
    link_sq = q * 0.0
    for k in range(80):
        kf = q * 0.0 + k
        first = math.where(kf < 0.5, shift, q * 0.0)
        diagonal = (base + 2.0 * kf) * (base + 2.0 * kf) + first - lam
        pivot = diagonal - link_sq / pivot
        pivot = math.where(pivot == 0.0, q * 0.0 + 1e-30, pivot)
        count = count + math.where(pivot < 0.0, q * 0.0 + 1.0, q * 0.0)
        link_sq = q * q * (1.0 + special * math.where(kf < 0.5, q * 0.0 + 1.0, q * 0.0))
    return count


@operation
def _characteristic_value[F: fp](q: F, base: F, special: F, shift_sign: F, n: F) -> F:
    """The (n + 1)-th smallest eigenvalue of the truncated matrix, by 120 bisection steps on the Sturm count."""
    bound = math.abs(q)
    shift = shift_sign * q
    lo = q * 0.0 - 3.0 * bound - 4.0
    hi = (base + 160.0) * (base + 160.0) + 4.0 * bound + 4.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        below = _sturm_below(mid, q, base, special, shift)
        go_down = below > n + 0.5
        hi = math.where(go_down, mid, hi)
        lo = math.where(go_down, lo, mid)
    return 0.5 * (lo + hi)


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
        basis = math.where(sine > 0.5, math.sin(angle), math.cos(angle))
        basis_slope = math.where(sine > 0.5, (base + 2.0 * kf) * math.cos(angle), -(base + 2.0 * kf) * math.sin(angle))
        inside = math.where(kf < n + 0.5, x * 0.0 + 1.0, x * 0.0)
        constant_term = math.where((kf < 0.5) and (special > 0.5), x * 0.0 + root_two, x * 0.0 + 1.0)
        value_f = value_f + inside * v * constant_term * basis
        slope_f = slope_f + inside * v * constant_term * basis_slope
        norm_f = norm_f + inside * v * v
        f_at_n = math.where(kf == n, v, f_at_n)
        diagonal = (base + 2.0 * kf) * (base + 2.0 * kf) + math.where(kf < 0.5, shift, x * 0.0) - lam
        link_here = q * math.where((kf < 0.5) and (special > 0.5), x * 0.0 + sqrt_two, x * 0.0 + 1.0)
        link_prev = q * math.where((kf > 0.5) and (kf < 1.5) and (special > 0.5), x * 0.0 + sqrt_two, x * 0.0 + 1.0)
        advance = math.where(kf < n - 0.5, x * 0.0 + 1.0, x * 0.0)
        v_next = -(diagonal * v + link_prev * v_prev) / link_here
        v_prev = math.where(advance > 0.5, v, v_prev)
        v = math.where(advance > 0.5, v_next, v)
        grown = math.abs(v) > 1e10
        rescale = math.where(grown, x * 0.0 + 1e-10, x * 0.0 + 1.0)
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
        basis = math.where(sine > 0.5, math.sin(angle), math.cos(angle))
        basis_slope = math.where(sine > 0.5, (base + 2.0 * kb) * math.cos(angle), -(base + 2.0 * kb) * math.sin(angle))
        outside = math.where(kb > n + 0.5, x * 0.0 + 1.0, x * 0.0)
        constant_term = math.where((kb < 0.5) and (special > 0.5), x * 0.0 + root_two, x * 0.0 + 1.0)
        value_b = value_b + outside * v * constant_term * basis
        slope_b = slope_b + outside * v * constant_term * basis_slope
        norm_b = norm_b + outside * v * v
        b_at_n = math.where(kb == n, v, b_at_n)
        diagonal = (base + 2.0 * kb) * (base + 2.0 * kb) + math.where(kb < 0.5, shift, x * 0.0) - lam
        link_here = q * math.where((kb < 0.5) and (special > 0.5), x * 0.0 + sqrt_two, x * 0.0 + 1.0)
        link_prev = q * math.where((kb > 0.5) and (kb < 1.5) and (special > 0.5), x * 0.0 + sqrt_two, x * 0.0 + 1.0)
        advance = math.where(kb > n + 0.5, x * 0.0 + 1.0, x * 0.0)
        v_back = -(diagonal * v + link_here * v_next) / link_prev
        v_next = math.where(advance > 0.5, v, v_next)
        v = math.where(advance > 0.5, v_back, v)
        grown = math.abs(v) > 1e10
        rescale = math.where(grown, x * 0.0 + 1e-10, x * 0.0 + 1.0)
        v = v * rescale
        v_next = v_next * rescale
        value_b = value_b * rescale
        slope_b = slope_b * rescale
        norm_b = norm_b * rescale * rescale
        b_at_n = b_at_n * rescale
    ratio = f_at_n / math.where(b_at_n == 0.0, x * 0.0 + 1e-30, b_at_n)
    value = value_f + ratio * value_b
    slope = slope_f + ratio * slope_b
    norm = norm_f + ratio * ratio * norm_b
    scale = math.where(f_at_n < 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0) / math.sqrt(norm)
    return value * scale, slope * scale


@kernel
def _mathieu_nodes[F: fp](index: Vector[F], base: F, special: F, shift_sign: F, n: F, q_max: F):
    value_out = empty_like(index)
    for i in items(index.shape[0]):
        q = index[i]
        value = _characteristic_value(q, base, special, shift_sign, n)
        outside = q * 0.0 / (q * 0.0)
        value_out[i] = math.where(math.abs(q) > q_max, outside, value)
    return value_out


@kernel
def _periodic_nodes[F: fp](index: Vector[F], q: F, base: F, special: F, shift_sign: F, n: F, sine: F, q_max: F):
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        value, slope = _periodic_at(index[i], q, base, special, shift_sign, n, sine)
        outside = index[i] * 0.0 / (index[i] * 0.0)
        invalid = math.abs(q) > q_max
        value_out[i] = math.where(invalid, outside, value)
        slope_out[i] = math.where(invalid, outside, slope)
    return value_out, slope_out


def _characteristic(q, base: float, special: float, shift_sign: float, n: int, dtype: type, device) -> Tensor:
    values = np.asarray(q, dtype=dtype)
    index_max = 10 if dtype is np.float64 else 4
    q_max = 80.0 if n <= index_max else -1.0
    scalars = (dtype(base), dtype(special), dtype(shift_sign), dtype(n), dtype(q_max))
    if device is None:
        return _mathieu_nodes(values, *scalars)
    return _mathieu_nodes[device](values, *scalars)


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


def mathieu_a(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value a_m(q) at each q of an array, as scipy.special.mathieu_a(m, q), for integer m >= 0: the
    cosine basis with base 0 (m even, n = m/2) or base 1 with the +q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 0:
        raise ValueError(f"mathieu_a needs an order m >= 0, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 0.0, 1.0, 0.0, m // 2, dtype, device)
    return _characteristic(q, 1.0, 0.0, 1.0, (m - 1) // 2, dtype, device)


def mathieu_b(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value b_m(q) at each q of an array, as scipy.special.mathieu_b(m, q), for integer m >= 1: the
    sine basis with base 2 (m even, n = m/2 - 1) or base 1 with the -q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 1:
        raise ValueError(f"mathieu_b needs an order m >= 1, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 2.0, 0.0, 0.0, m // 2 - 1, dtype, device)
    return _characteristic(q, 1.0, 0.0, -1.0, (m - 1) // 2, dtype, device)


def mathieu_cem(m: int, q: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The even periodic Mathieu function cem(m, q, x) and its derivative in x (radians), at each x of an array given
    in degrees, as scipy.special.mathieu_cem(m, q, x). Normalised as scipy: the integral over [0, 2 pi] of its square
    is pi. NaN outside the validated region (module docstring)."""
    if m < 0:
        raise ValueError(f"mathieu_cem needs an order m >= 0, got m = {m}")
    x_radians = np.asarray(x, dtype=np.float64) * np.pi / 180.0
    if m % 2 == 0:
        return _periodic(x_radians, q, 0.0, 1.0, 0.0, m // 2, 0.0, m, dtype, device)
    return _periodic(x_radians, q, 1.0, 0.0, 1.0, (m - 1) // 2, 0.0, m, dtype, device)


def mathieu_sem(m: int, q: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The odd periodic Mathieu function sem(m, q, x) and its derivative in x (radians), at each x of an array given
    in degrees, as scipy.special.mathieu_sem(m, q, x). Normalised as scipy: the integral over [0, 2 pi] of its square
    is pi. NaN outside the validated region (module docstring)."""
    if m < 1:
        raise ValueError(f"mathieu_sem needs an order m >= 1, got m = {m}")
    x_radians = np.asarray(x, dtype=np.float64) * np.pi / 180.0
    if m % 2 == 0:
        return _periodic(x_radians, q, 2.0, 0.0, 0.0, m // 2 - 1, 1.0, m, dtype, device)
    return _periodic(x_radians, q, 1.0, 0.0, -1.0, (m - 1) // 2, 1.0, m, dtype, device)
