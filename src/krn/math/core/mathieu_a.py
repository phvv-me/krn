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

from ...frontend.tensor import Tensor
from ._characteristic import _characteristic


def mathieu_a(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value a_m(q) at each q of an array, as scipy.special.mathieu_a(m, q), for integer m >= 0: the
    cosine basis with base 0 (m even, n = m/2) or base 1 with the +q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 0:
        raise ValueError(f"mathieu_a needs an order m >= 0, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 0.0, 1.0, 0.0, m // 2, dtype, device)
    return _characteristic(q, 1.0, 0.0, 1.0, (m - 1) // 2, dtype, device)
