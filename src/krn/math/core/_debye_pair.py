from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _debye_pair[F: fp](x: F, nu: F) -> tuple[F, F]:
    """I(nu, x) and K(nu, x) for large nu by Debye's uniform expansion at z = x / nu, with the first two correction
    terms of U(p) at p = 1 / sqrt(1 + z**2). Each is an exponential of nu eta(z), so a value past the float range comes
    out as exactly 0 or infinity from the type's own exp, with no range test."""
    z = x / nu
    root = math.sqrt(1.0 + z * z)
    t = 1.0 / root
    eta = root + math.log(z / (1.0 + root))
    u1 = (3.0 * t - 5.0 * t * t * t) / 24.0 / nu
    u2 = (81.0 * t * t - 462.0 * t * t * t * t + 385.0 * t * t * t * t * t * t) / 1152.0 / (nu * nu)
    i_value = math.exp(nu * eta) * (1.0 + u1 + u2) / math.sqrt(2.0 * math.pi * nu * root)
    k_value = math.sqrt(math.pi / (2.0 * nu)) * math.exp(-nu * eta) * (1.0 - u1 + u2) / math.sqrt(root)
    return i_value, k_value
