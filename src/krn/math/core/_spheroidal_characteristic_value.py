from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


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
