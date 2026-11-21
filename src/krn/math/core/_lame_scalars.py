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
