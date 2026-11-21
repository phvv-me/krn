from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _erfc_corrected[F: fp](t: F, splitter: float, error: float) -> F:
    """erfc(t / sqrt 2), with the rounding of its argument z = t * 0.7071067811865476 corrected where z exceeds one.

    The exact argument is z + d, where d is the rounding of that product, computed exactly by Dekker's product of
    Veltkamp's splits of t and of the constant (`splitter` is 2**s + 1 for the significand of F), plus t * error, the
    rounding of the constant. Where erfc(z) is nonzero, erfc(z + d) is erfc(z) (1 - (2 z + 1 / z) d) to first order."""
    z = t * 0.7071067811865476
    erfc_z = math.erfc(z)
    scaled = splitter * t
    t_high = scaled - (scaled - t)
    t_low = t - t_high
    scaled_c = splitter * 0.7071067811865476
    c_high = scaled_c - (scaled_c - 0.7071067811865476)
    c_low = 0.7071067811865476 - c_high
    product_error = ((t_high * c_high - z) + t_high * c_low + t_low * c_high) + t_low * c_low
    d = product_error + t * error
    return math.where(z > 1.0 and erfc_z > 0.0, erfc_z * (1.0 - (2.0 * z + 1.0 / z) * d), erfc_z)
