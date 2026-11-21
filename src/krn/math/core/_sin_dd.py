from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _sin_dd[F: fp](rh: F, rl: F) -> tuple[F, F]:
    """sin(rh + rl) as a double-float: the Cephes sinf polynomial on rh, with rl as its first-order correction."""
    zz = rh * rh
    poly = ((-1.9515295891e-4) * zz + 8.3321608736e-3) * zz - 1.6666654611e-1
    u = rh * zz * poly + rl
    hi = rh + u
    return hi, (rh - hi) + u
