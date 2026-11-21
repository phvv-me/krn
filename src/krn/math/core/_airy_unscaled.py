from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._airy_scaled import _airy_scaled


@kernel
def _airy_unscaled[F: fp](x: F) -> tuple[F, F, F, F]:
    """Ai, Ai', Bi and Bi' unscaled: the scaled values times e**-zeta (Ai) and e**zeta (Bi) on x above 0, with zeta
    taken from x clamped positive so that the exponents are finite where the result is; Bi and Bi' are +infinity at
    x = +infinity."""
    ai, aip, bi, bip = _airy_scaled(x)
    xp = math.where(x > 0.0, x, 1.0)
    z = xp * math.sqrt(xp) * (2.0 / 3.0)
    down = math.where(x > 0.0, math.exp(-z), 1.0)
    up = math.where(x > 0.0, math.exp(z), 1.0)
    at_inf = x == math.inf
    return (
        ai * down,
        math.where(at_inf, 0.0, aip * down),
        math.where(at_inf, math.inf, bi * up),
        math.where(at_inf, math.inf, bip * up),
    )
