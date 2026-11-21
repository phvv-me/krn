from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._row import _row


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
