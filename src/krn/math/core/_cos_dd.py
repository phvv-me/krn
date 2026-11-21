from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _cos_dd[F: fp](rh: F, rl: F) -> tuple[F, F]:
    """cos(rh + rl) as a double-float: the Cephes cosf polynomial, the rounding of 1 - zz/2 carried in the low word."""
    zz = rh * rh
    poly = ((2.443315711809948e-5) * zz - 1.388731625493765e-3) * zz + 4.166664568298827e-2
    half = 0.5 * zz
    s = 1.0 - half
    e = (1.0 - s) - half
    u = e + (zz * zz * poly - rh * rl)
    hi = s + u
    return hi, (s - hi) + u
