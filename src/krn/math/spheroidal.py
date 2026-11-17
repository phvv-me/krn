"""The prolate and oblate spheroidal characteristic values and angular functions of the first kind, as scipy.special
(pro_cv, obl_cv, pro_ang1, obl_ang1 and their _cv variants with the characteristic value given), for real c and
integer 0 <= m <= n. The angular equation is (1 - x^2) y'' - 2 x y' + (lam - s c^2 x^2 - m^2 / (1 - x^2)) y = 0, with
s = +1 for prolate and s = -1 for oblate, and lam the characteristic value.

The characteristic value is the (j + 1)-th smallest eigenvalue of the class matrix: with k0 = m + (n - m) % 2 and
j = (n - k0) / 2, the rows k = k0 + 2i of the expansion S = sum_k d_k P_k^m(x) give a tridiagonal matrix with
diagonal k (k + 1) + s c^2 b_k, the upper link s c^2 c_(k+2) and the lower link s c^2 a_(k-2), where a, b, c are the
coefficients of eta^2 P_k^m = a_k P_(k+2)^m + b_k P_k^m + c_k P_(k-2)^m. The product of the links is positive, so the
eigenvalue is found by bisection on the Sturm count of 32 rows, 120 steps.

The angular function has the power series S = sum a_k x^k about x = 0 (an ordinary point), which is the even or the
odd solution. Multiplying the equation by (1 - x^2)^2 gives (k + 2)(k + 1) a_(k+2) = -[(lam - m^2 - 2 k^2) a_k +
((k - 2)(k - 1) - lam - s c^2) a_(k-2) + s c^2 a_(k-4)], so the series is run from the initial value of the
normalisation, which is scipy's: S(0) = P_n^m(0) for n - m even and S'(0) = P_n^m'(0) for n - m odd, with P_n^m
without the Condon-Shortley phase. Because the series is taken from the eigenvalue alone, no eigenvector is formed.

Validated region, measured against scipy, which agrees with a 40-digit independent computation wherever it is
accurate; scipy is off by up to 1 at c below 1e-6, by 1e-5 at c = 30 and by 2e-6 at n = 28, so those points use the
40-digit reference. Characteristic values: to 5e-15 relative for 0 <= c <= 30, m <= 10, n <= 30. Angular functions: to
3e-11 for n <= 12, m <= 8, |c| <= 10 and |x| <= 0.9; to 8e-9 for 13 <= n <= 20 (the Sturm count rounds at about eps
times the largest diagonal entry, and the eigenvalue error is amplified towards |x| = 1; the 40-digit reference agrees
at that size). The series has 360 terms, so the truncation at |x| = 0.9 is 0.9^360. float32, on the default device:
characteristic values to 4e-7 for m <= 8, n <= 10, |c| <= 15; angular functions to 2e-3 for m <= 4, n <= 8, |c| <= 10
and |x| <= 0.9 (the slope loses digits faster than the value as m grows). NaN outside: |x| > 0.9 or |c| > 10 for the
angular functions, the order limits of each dtype above (float64: characteristic values m <= 10, n <= 30, |c| <= 30;
angular m <= 8, n <= 20), and the float32 ones (characteristic values m <= 8, n <= 10, |c| <= 15; angular m <= 4,
n <= 8). Not provided: the radial functions (pro_rad1, obl_rad1, ...), the sequences (pro_cv_seq, obl_cv_seq), and
complex c."""

import numpy as np

from krn import math
from krn._internals.operation import operation
from krn.frontend.iteration import items
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector, empty_like
from krn.frontend.tensor import Tensor
from krn.types.numbers.floating import fp

# The validated limits (module docstring) per dtype: (max n, max m, max |c|) for the characteristic values and
# (max n, max m) for the angular functions.
CV_LIMITS: dict[type, tuple[int, int, float]] = {np.float64: (30, 10, 30.0), np.float32: (10, 8, 15.0)}
ANG_LIMITS: dict[type, tuple[int, int]] = {np.float64: (20, 8), np.float32: (8, 4)}


@operation
def _link_a[F: fp](k: F, m: F) -> F:
    """The coefficient a_k of eta^2 P_k^m = a_k P_(k+2)^m + b_k P_k^m + c_k P_(k-2)^m."""
    return (k - m + 1.0) * (k - m + 2.0) / ((2.0 * k + 1.0) * (2.0 * k + 3.0))


@operation
def _link_b[F: fp](k: F, m: F) -> F:
    """The coefficient b_k of eta^2 P_k^m (see _link_a)."""
    first = (k - m + 1.0) * (k + m + 1.0) / ((2.0 * k + 1.0) * (2.0 * k + 3.0))
    return first + (k + m) * (k - m) / ((2.0 * k + 1.0) * (2.0 * k - 1.0))


@operation
def _link_c[F: fp](k: F, m: F) -> F:
    """The coefficient c_k of eta^2 P_k^m (see _link_a)."""
    return (k + m) * (k + m - 1.0) / ((2.0 * k + 1.0) * (2.0 * k - 1.0))


@operation
def _class_row[F: fp](k: F, m: F, c2: F, s: F) -> tuple[F, F, F]:
    """The diagonal, the upper link and the lower link of the class matrix at the row k (before the eigenvalue)."""
    diagonal = k * (k + 1.0) + s * c2 * _link_b(k, m)
    upper = s * c2 * _link_c(k + 2.0, m)
    lower = s * c2 * _link_a(k - 2.0, m)
    return diagonal, upper, lower


@operation
def _radius[F: fp](c2: F, k0: F, m: F, s: F) -> F:
    """A bound on the eigenvalues of the 32-row truncation: the largest Gershgorin radius."""
    bound = c2 * 0.0
    for i in range(32):
        kf = c2 * 0.0 + k0 + 2.0 * (c2 * 0.0 + i)
        diagonal, upper, lower = _class_row(kf, m, c2, s)
        reach = math.abs(diagonal) + math.abs(upper) + math.abs(lower)
        bound = math.where(reach > bound, reach, bound)
    return bound


@operation
def _sturm_below[F: fp](lam: F, c2: F, k0: F, m: F, s: F) -> F:
    """The number of eigenvalues of the 32-row truncation below lam, as the count of negative pivots of the symmetric
    tridiagonal factorisation, whose link between rows i - 1 and i is upper_(i-1) lower_i (positive)."""
    count = lam * 0.0
    pivot = lam * 0.0
    upper_prev = lam * 0.0
    for i in range(32):
        kf = lam * 0.0 + k0 + 2.0 * (lam * 0.0 + i)
        diagonal, upper, lower = _class_row(kf, m, c2, s)
        link = upper_prev * lower
        guard = math.where(pivot == 0.0, lam * 0.0 + 1e-30, pivot)
        pivot = (diagonal - lam) - link / guard
        count = count + math.where(pivot < 0.0, lam * 0.0 + 1.0, lam * 0.0)
        upper_prev = upper
    return count


@operation
def _characteristic_value[F: fp](c2: F, k0: F, index: F, m: F, s: F) -> F:
    """The (index + 1)-th smallest eigenvalue of the class matrix, by 120 bisection steps on the Sturm count."""
    bound = _radius(c2, k0, m, s)
    lo = -bound
    hi = bound
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        below = _sturm_below(mid, c2, k0, m, s)
        go_down = below > index + 0.5
        hi = math.where(go_down, mid, hi)
        lo = math.where(go_down, lo, mid)
    return 0.5 * (lo + hi)


@operation
def _series_at[F: fp](x: F, c2: F, s: F, m: F, lam: F, start: F, odd: F) -> tuple[F, F]:
    """The series sum a_k x^k and its derivative sum k a_k x^(k-1) over 360 terms of one parity chain: the even chain
    (odd = 0) starts at a_0 = start, the odd chain (odd = 1) starts at a_1 = start. The chain of the other parity stays
    zero, so both chains are summed and the result is the one selected by the start."""
    x2 = x * x
    x_safe = math.where(x == 0.0, x * 0.0 + 1.0, x)
    value = x * 0.0
    slope = x * 0.0
    a_k = start
    a_km2 = x * 0.0
    a_km4 = x * 0.0
    power = x * 0.0 + (1.0 - odd) + odd * x
    for j in range(180):
        kf = 2.0 * (x * 0.0 + j) + odd
        value = value + a_k * power
        slope = slope + kf * a_k * power / x_safe
        a_next = -(
            (lam - m * m - 2.0 * kf * kf) * a_k + ((kf - 2.0) * (kf - 1.0) - lam - s * c2) * a_km2 + s * c2 * a_km4
        ) / ((kf + 2.0) * (kf + 1.0))
        a_km4 = a_km2
        a_km2 = a_k
        a_k = a_next
        power = power * x2
    slope = math.where(x == 0.0, odd * start, slope)
    return value, slope


@operation
def _angular_at[F: fp](x: F, c2: F, s: F, m: F, lam: F, a_even: F, a_odd: F) -> tuple[F, F]:
    """The angular function and its derivative at x for the characteristic value lam: the even chain from a_even and
    the odd chain from a_odd (one of them is zero, from the parity of n - m)."""
    even_value, even_slope = _series_at(x, c2, s, m, lam, a_even, x * 0.0)
    odd_value, odd_slope = _series_at(x, c2, s, m, lam, a_odd, x * 0.0 + 1.0)
    return even_value + odd_value, even_slope + odd_slope


@kernel
def _cv_nodes[F: fp](c: Vector[F], k0: F, index: F, m: F, s: F, invalid: F, c_max: F):
    value_out = empty_like(c)
    for i in items(c.shape[0]):
        c2 = c[i] * c[i]
        lam = _characteristic_value(c2, k0, index, m, s)
        outside = c[i] * 0.0 / (c[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(c[i]) > c_max)
        value_out[i] = math.where(bad, outside, lam)
    return value_out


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


@kernel
def _angular_cv_nodes[F: fp](x: Vector[F], c: Vector[F], cv: Vector[F], m: F, s: F, a_even: F, a_odd: F, invalid: F):
    value_out = empty_like(x)
    slope_out = empty_like(x)
    for i in items(x.shape[0]):
        c2 = c[i] * c[i]
        value, slope = _angular_at(x[i], c2, s, m, cv[i], a_even, a_odd)
        outside = x[i] * 0.0 / (x[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(x[i]) > 0.9) or (math.abs(c[i]) > 10.0)
        value_out[i] = math.where(bad, outside, value)
        slope_out[i] = math.where(bad, outside, slope)
    return value_out, slope_out


def _legendre_at_zero(m: int, n: int) -> tuple[float, float]:
    """P_n^m(0) and P_(n-1)^m(0), without the Condon-Shortley phase, by the recurrence in k at x = 0."""
    values = {m: float(np.prod(np.arange(1, 2 * m, 2, dtype=np.float64))), m + 1: 0.0}
    for k in range(m + 2, n + 1):
        values[k] = -(k + m - 1) * values[k - 2] / (k - m)
    return values[n], values.get(n - 1, 0.0)


def _scalars(m: int, n: int, s: float, dtype: type, n_max: int, m_max: int) -> tuple:
    """The scalars of the kernels for the order m and degree n: k0, the index in the class, m, s, the two series starts
    (the parity of n - m picks one), and the flag of a call outside the validated orders (n <= n_max, m <= m_max)."""
    if m < 0 or n < m:
        raise ValueError(f"the spheroidal functions need 0 <= m <= n, got m = {m}, n = {n}")
    k0 = m + (n - m) % 2
    index = (n - k0) // 2
    p_n, p_n_minus = _legendre_at_zero(m, n)
    even = (n - m) % 2 == 0
    a_even = p_n if even else 0.0
    a_odd = 0.0 if even else (n + m) * p_n_minus
    invalid = not (m <= m_max and n <= n_max)
    return tuple(dtype(v) for v in (k0, index, m, s, a_even, a_odd, 1.0 if invalid else 0.0))


def _broadcast(*arrays, dtype: type) -> list[np.ndarray]:
    shaped = np.broadcast_arrays(*(np.asarray(a, dtype=dtype) for a in arrays))
    return [np.ravel(a) for a in shaped]


def _characteristic(m: int, n: int, c, s: float, dtype: type, device) -> Tensor:
    n_max, m_max, c_max = CV_LIMITS[dtype]
    (c_v,) = _broadcast(c, dtype=dtype)
    k0, index, m_f, s_f, _, _, invalid = _scalars(m, n, s, dtype, n_max, m_max)
    c_limit = dtype(c_max)
    if device is None:
        return _cv_nodes(c_v, k0, index, m_f, s_f, invalid, c_limit)
    return _cv_nodes[device](c_v, k0, index, m_f, s_f, invalid, c_limit)


def pro_cv(m: int, n: int, c, dtype: type = np.float64, device=None) -> Tensor:
    """The prolate characteristic value cv(m, n, c) at each c of an array, as scipy.special.pro_cv(m, n, c), returned
    flat. NaN outside the validated region (module docstring)."""
    return _characteristic(m, n, c, 1.0, dtype, device)


def obl_cv(m: int, n: int, c, dtype: type = np.float64, device=None) -> Tensor:
    """The oblate characteristic value cv(m, n, c) at each c of an array, as scipy.special.obl_cv(m, n, c), returned
    flat. NaN outside the validated region (module docstring)."""
    return _characteristic(m, n, c, -1.0, dtype, device)


def _angular(m, n, c, x, s, dtype, device):
    c_v, x_v = _broadcast(c, x, dtype=dtype)
    n_max, m_max = ANG_LIMITS[dtype]
    k0, index, m_f, s_f, a_even, a_odd, invalid = _scalars(m, n, s, dtype, n_max, m_max)
    if device is None:
        return _angular_nodes(x_v, c_v, k0, index, m_f, s_f, a_even, a_odd, invalid)
    return _angular_nodes[device](x_v, c_v, k0, index, m_f, s_f, a_even, a_odd, invalid)


def pro_ang1(m: int, n: int, c, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The prolate angular function S(m, n, c, x) and its derivative in x at each element of the broadcast of c and x,
    as scipy.special.pro_ang1(m, n, c, x), returned flat. NaN outside the validated region (module docstring)."""
    return _angular(m, n, c, x, 1.0, dtype, device)


def obl_ang1(m: int, n: int, c, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The oblate angular function and its derivative in x, as scipy.special.obl_ang1(m, n, c, x). NaN outside the
    validated region (module docstring)."""
    return _angular(m, n, c, x, -1.0, dtype, device)


def _angular_given(m, n, c, cv, x, s, dtype, device):
    c_v, cv_v, x_v = _broadcast(c, cv, x, dtype=dtype)
    n_max, m_max = ANG_LIMITS[dtype]
    _, _, m_f, s_f, a_even, a_odd, invalid = _scalars(m, n, s, dtype, n_max, m_max)
    if device is None:
        return _angular_cv_nodes(x_v, c_v, cv_v, m_f, s_f, a_even, a_odd, invalid)
    return _angular_cv_nodes[device](x_v, c_v, cv_v, m_f, s_f, a_even, a_odd, invalid)


def pro_ang1_cv(m: int, n: int, c, cv, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The prolate angular function with the characteristic value cv given, as scipy.special.pro_ang1_cv(m, n, c,
    cv, x)."""
    return _angular_given(m, n, c, cv, x, 1.0, dtype, device)


def obl_ang1_cv(m: int, n: int, c, cv, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The oblate angular function with the characteristic value cv given, as scipy.special.obl_ang1_cv(m, n, c,
    cv, x)."""
    return _angular_given(m, n, c, cv, x, -1.0, dtype, device)
