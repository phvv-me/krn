from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _hankel_pq[F: fp](x: F, mu: F) -> tuple[F, F]:
    """The Hankel expansion's P and Q for order nu with mu = 4 nu**2 at x above 30: P = sum of (-1)**k s_(2k) and
    Q = sum of (-1)**k s_(2k+1), where s_m = a_m / x**m and s_m / s_(m-1) = (mu - (2m-1)**2) / (8 m x), 10 terms."""
    ep = x * 0.0 + 1.0
    op = (mu - 1.0) / (8.0 * x)
    p = ep
    q = op
    sign = x * 0.0 + 1.0
    for k in range(1, 11):
        sign = sign * -1.0
        ep = (
            ep
            * (mu - (4 * k - 3) * (4 * k - 3))
            / (8 * (2 * k - 1))
            / x
            * (mu - (4 * k - 1) * (4 * k - 1))
            / (8 * (2 * k))
            / x
        )
        op = (
            op
            * (mu - (4 * k - 1) * (4 * k - 1))
            / (8 * (2 * k))
            / x
            * (mu - (4 * k + 1) * (4 * k + 1))
            / (8 * (2 * k + 1))
            / x
        )
        p = p + sign * ep
        q = q + sign * op
    return p, q
