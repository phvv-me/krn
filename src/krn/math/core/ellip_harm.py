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
