from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _ei_tail_sum[F: fp](x: F) -> F:
    """1 + sum of k! / x**k over 20 terms: the asymptotic series of x e**-x Ei(x), for x above 40."""
    scale = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 21):
        scale = scale * k / x
        total = total + scale
    return total
