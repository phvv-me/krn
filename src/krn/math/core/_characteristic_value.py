from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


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
