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

from ...frontend.tensor import Tensor
from ._spheroidal_characteristic import _characteristic


def pro_cv(m: int, n: int, c, dtype: type = np.float64, device=None) -> Tensor:
    """The prolate characteristic value cv(m, n, c) at each c of an array, as scipy.special.pro_cv(m, n, c), returned
    flat. NaN outside the validated region (module docstring)."""
    return _characteristic(m, n, c, 1.0, dtype, device)
