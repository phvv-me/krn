import numpy as np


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
