"""The ellipsoidal harmonics of scipy.special, for 0 < h2 < k2 (h2 = h^2, k2 = k^2): the Lamé functions of the
first kind E^p_n(s) (ellip_harm), of the second kind F^p_n(s) (ellip_harm_2) and the normalisation constants
gamma^p_n (ellip_normal), as scipy.special computes them, index p from 1 to 2n + 1.

The Lamé equation (s^2 - h2)(s^2 - k2) E'' + s (2 s^2 - h2 - k2) E' + (a - q s^2) E = 0, q = n (n + 1), has a polynomial
solution E = psi(s) P(w) with w = h2 - s^2, psi = s^(2 nu) |s^2 - h2|^e1 |s^2 - k2|^e2, and P = sum_j e_j w^j, in four
classes that scipy orders K, L, M, N: K has r + 1 members (psi = s^(n - 2r), e1 = e2 = 0), L has n - r (psi = s^(1 - n +
2r) |s^2 - h2|^(1/2)), M has n - r (the same with k2), N has r (psi = s^(n - 2r) |(s^2 - h2)(s^2 - k2)|^(1/2)), with
r = n // 2. The row equations are tridiagonal, a e_k = -B_k e_k - A_(k-1) e_(k-1) - C_(k+1) e_(k+1), and the products of
their links are positive, so the eigenvalue of the class index is the (index + 1)-th smallest, by bisection on the
Sturm count with 120 steps. The eigenvector comes from the rows read from the top coefficient e_m = 1 down, which needs
no division by the top coefficient; E is then monic in s (scipy's normalisation), and the class sign is signm for L,
signn for M and their product for N, as scipy applies it.

ellip_harm_2 is the integral F = (2n + 1) E(s) int_0^(1/s) du / (E(1/u)^2 sqrt((1 - u^2 k2)(1 - u^2 h2))), with u =
sin(t) / k, which removes the endpoint root exactly: F = (2n + 1) E(s) / k int_0^(asin(k/s)) dt / (E(k/sin t)^2
sqrt(1 - (h2/k2) sin^2 t)), by 32-point Gauss-Legendre (nodes by Newton on P_32). ellip_normal is
gamma = 8 int_0^h dx int_h^k dy (y^2 - x^2) E(y)^2 E(x)^2 / sqrt((k2 - y^2)(y^2 - h2)(h2 - x^2)(k2 - x^2)), with
y^2 = h2 + (k2 - h2) sin^2 phi and x = h sin t, a double midpoint sum of 32 by 32 non-negative terms (the factored form
cancels in float32).

Validated region, measured against scipy (scipy is the independent implementation, since mpmath has no Lamé functions in
this installation; the n = 1 values are the closed forms E^1_1 = s and gamma^1_1 = 160 pi / 3, gamma^2_1 = 20 pi, and
the n = 0 normalisation is 4 pi, as a 30-digit quadrature confirms). float64, on the CPU: ellip_harm to 1e-15 relative
to max(sqrt(k2), |s|)^n for n <= 17 (the scale keeps points near zeros of E honest), ellip_harm_2 to 3e-11 relative for
n <= 8 and s >= 1.02 k, ellip_normal to 1e-14 for n <= 8 and 1.5 <= k2 / h2 <= 10 (the midpoint sum resolves the peak
of 1/y only up to a ratio of about 10, and the near-degenerate shape k2 / h2 near 1 needs more nodes). float32, on the
default device: ellip_harm to 4e-7 (scale) for n <= 8, ellip_harm_2 to 2.3e-5 for n <= 6, ellip_normal to 1.3e-6 for
n <= 5 (not measured beyond these degrees; the host refuses them). The float32 limits come from the eigenvector, which
is sensitive to the eigenvalue where the eigenvalues cluster. NaN outside these regions."""

import numpy as np

from krn import math
from krn._internals.operation import operation
from krn.frontend.iteration import items
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector, empty_like
from krn.frontend.tensor import Tensor
from krn.types.numbers.floating import fp


@operation
def _row[F: fp](j: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F) -> tuple[F, F, F]:
    """The coefficients (A_j, B_j, C_j) of w^(j+1), w^j and w^(j-1) in the image of w^j under the Lamé operator, in the
    variable w = h2 - s^2, with B_j free of the eigenvalue (the row equation is A_(k-1) e_(k-1) + (B_k + a) e_k +
    C_(k+1) e_(k+1) = 0). nu is the class exponent (0 or 1/2), e1 and e2 are 0 or 1/2 for the roots of s^2 - h2 and
    s^2 - k2, qq is n (n + 1)."""
    sigma_one = h2 + k2
    diff = k2 - h2
    c2 = 8.0 * nu + 6.0 + 8.0 * e1 + 8.0 * e2
    c1 = -(8.0 * nu + 4.0) * sigma_one - 8.0 * e1 * k2 - 8.0 * e2 * h2
    c0 = (8.0 * nu + 2.0) * h2 * k2
    p2 = c2
    p1 = -2.0 * h2 * c2 - c1
    p0 = c2 * h2 * h2 + c1 * h2 + c0
    p01 = nu * (4.0 * nu + 2.0) + (4.0 * e1 * e1 + 2.0 * e1) + (4.0 * e2 * e2 + 2.0 * e2)
    p01 = p01 + 8.0 * nu * (e1 + e2) + 8.0 * e1 * e2 - qq
    p00 = -4.0 * nu * nu * sigma_one + 4.0 * e1 * e1 * (h2 - k2) - 2.0 * e1 * h2
    p00 = p00 + 4.0 * e2 * e2 * (k2 - h2) - 2.0 * e2 * k2 - 8.0 * nu * e1 * k2 - 8.0 * nu * e2 * h2
    r1 = -p01
    r0 = p01 * h2 + p00
    a_j = -4.0 * j * (j - 1.0) - j * p2 + r1
    b_j = 4.0 * j * (j - 1.0) * (h2 - diff) - j * p1 + r0
    c_j = 4.0 * j * (j - 1.0) * h2 * diff - j * p0
    return a_j, b_j, c_j


@operation
def _lame_radius[F: fp](h2: F, k2: F, nu: F, e1: F, e2: F, qq: F) -> F:
    """A bound on the eigenvalues of the 9 x 9 truncation: the largest Gershgorin radius over its rows."""
    radius = h2 * 0.0
    link = h2 * 0.0
    for k in range(9):
        kf = h2 * 0.0 + k
        a_k, b_k, _ = _row(kf, h2, k2, nu, e1, e2, qq)
        _, _, c_next = _row(kf + 1.0, h2, k2, nu, e1, e2, qq)
        reach = math.abs(b_k) + math.sqrt(math.abs(link)) + math.sqrt(math.abs(c_next * a_k))
        radius = math.where(reach > radius, reach, radius)
        link = c_next * a_k
    return radius


@operation
def _sturm_below[F: fp](lam: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F) -> F:
    """The number of eigenvalues of the rows 0 to m below lam, as the count of negative pivots of the symmetrised
    tridiagonal matrix: the link between rows k - 1 and k is C_k A_(k-1), which is positive for k <= m."""
    count = lam * 0.0
    pivot = lam * 0.0
    link = lam * 0.0
    for k in range(9):
        kf = lam * 0.0 + k
        a_k, b_k, _ = _row(kf, h2, k2, nu, e1, e2, qq)
        _, _, c_next = _row(kf + 1.0, h2, k2, nu, e1, e2, qq)
        guard = math.where(pivot == 0.0, lam * 0.0 + 1e-30, pivot)
        pivot = (-b_k - lam) - link / guard
        counted = math.where((kf < m + 0.5) and (pivot < 0.0), lam * 0.0 + 1.0, lam * 0.0)
        count = count + counted
        link = c_next * a_k
    return count


@operation
def _lame_eigenvalue[F: fp](h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F, index: F) -> F:
    """The eigenvalue a of the class index, the (index + 1)-th smallest, by 120 bisection steps on the Sturm count."""
    bound = _lame_radius(h2, k2, nu, e1, e2, qq)
    lo = -bound
    hi = bound
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        below = _sturm_below(mid, h2, k2, nu, e1, e2, qq, m)
        go_down = below > index + 0.5
        hi = math.where(go_down, mid, hi)
        lo = math.where(go_down, lo, mid)
    return 0.5 * (lo + hi)


@operation
def _lame_value[F: fp](s: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F, a: F, sign: F, m_sign: F) -> F:
    """The Lamé function at s for the eigenvalue a: the backward sweep from e_m = 1 down to e_0, the coefficients
    accumulated by Horner in w = h2 - s^2, then the class prefactor psi, the sign and (-1)^m for the monic form."""
    w = h2 - s * s
    e_hi = s * 0.0
    e_lo = s * 0.0
    acc = s * 0.0
    for j in range(9):
        kf = s * 0.0 + (8 - j)
        e_lo = math.where(kf == m, s * 0.0 + 1.0, e_lo)
        acc = acc * w + e_lo
        a_below, _, _ = _row(kf - 1.0, h2, k2, nu, e1, e2, qq)
        _, b_k, _ = _row(kf, h2, k2, nu, e1, e2, qq)
        _, _, c_above = _row(kf + 1.0, h2, k2, nu, e1, e2, qq)
        active = (kf > 0.5) and (kf < m + 0.5)
        divisor = math.where(active, a_below, s * 0.0 + 1.0)
        numerator = -((b_k + a) * e_lo + c_above * e_hi)
        e_new = math.where(active, numerator / divisor, s * 0.0)
        e_hi = e_lo
        e_lo = e_new
    s_power = math.where(nu > 0.25, s, s * 0.0 + 1.0)
    root_h = math.where(e1 > 0.25, math.sqrt(math.abs(s * s - h2)), s * 0.0 + 1.0)
    root_k = math.where(e2 > 0.25, math.sqrt(math.abs(s * s - k2)), s * 0.0 + 1.0)
    return sign * s_power * root_h * root_k * m_sign * acc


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


def _lame_class(n: int, p: int) -> tuple[int, float, float, float, int]:
    """The index within its class, nu, e1, e2 and the degree m of P for the scipy order p of degree n (classes K, L,
    M, N in that order, each with the eigenvalues ascending)."""
    r = n // 2
    shift = n - 2 * r
    if p <= r + 1:
        return p - 1, shift / 2, 0.0, 0.0, r
    if p <= n + 1:
        return p - r - 2, (1 - shift) / 2, 0.5, 0.0, n - 1 - r
    if p <= 2 * n + 1 - r:
        return p - n - 2, (1 - shift) / 2, 0.0, 0.5, n - 1 - r
    return p - 2 * n - 2 + r, shift / 2, 0.5, 0.5, r - 1


def _lame_scalars(n: int, p: int, signs: tuple[int, int], n_max: int, dtype: type) -> tuple:
    """The scalars of the kernels for (n, p): nu, e1, e2, n (n + 1), m, the index, (-1)^m, the class sign and the flag
    that marks the call outside the validated degree or the order range."""
    if n < 0:
        raise ValueError(f"the ellipsoidal harmonics need a degree n >= 0, got n = {n}")
    index, nu, e1, e2, m = _lame_class(n, p) if 1 <= p <= 2 * n + 1 else (0, 0.0, 0.0, 0.0, 0)
    sign = (signs[0] if e1 else 1) * (signs[1] if e2 else 1)
    invalid = not (1 <= p <= 2 * n + 1 and n <= n_max)
    return tuple(
        dtype(v) for v in (nu, e1, e2, n * (n + 1), m, index, -1.0 if m % 2 else 1.0, sign, 1.0 if invalid else 0.0)
    )


def _broadcast(*arrays, dtype: type) -> list[np.ndarray]:
    shaped = np.broadcast_arrays(*(np.asarray(a, dtype=dtype) for a in arrays))
    return [np.ravel(a) for a in shaped]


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


def ellip_normal(h2, k2, n: int, p: int, dtype: type = np.float64, device=None) -> Tensor:
    """The normalisation constant gamma^p_n at each element of the broadcast of h2 and k2, as
    scipy.special.ellip_normal(h2, k2, n, p), returned flat. NaN outside the validated region (module docstring)."""
    h2_v, k2_v = _broadcast(h2, k2, dtype=dtype)
    n_max = 8 if dtype is np.float64 else 5
    nu, e1, e2, qq, m, index, m_sign, _, invalid = _lame_scalars(n, p, (1, 1), n_max, dtype)
    if device is None:
        return _normal_nodes(h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, invalid)
    return _normal_nodes[device](h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, invalid)
