from ._base import Binary, fp, math, operation
from ._beta_stirling import _beta_stirling


@operation
def _poch_log[F: fp](z: F, m: F) -> F:
    """log(gamma(z + m) / gamma(z)) for z > 0 and z + m > 0, as m log z + (z + m - 1/2) log1p(m / z) - m plus the
    Stirling remainders c(z + m) - c(z) (see _beta_stirling), so the large logarithms of gamma never meet."""
    near = math.abs(m) < 0.5 * z
    ratio = math.log1p(m / z) if near else math.log((z + m) / z)
    return m * math.log(z) + (z + m - 0.5) * ratio - m + _beta_stirling(z + m) - _beta_stirling(z)


@Binary
@operation
def poch[F: fp](z: F, m: F) -> F:
    """The Pochhammer symbol gamma(z + m) / gamma(z) for z > 0 and z + m > 0, and as scipy's for z = 0 (1 at m = 0, 0
    above); any other argument gives NaN."""
    product = z * 0.0 + 1.0
    for k in range(16):
        product = product * (z + k) if m > k else product
    value = product if (m >= 0.0) and (m == math.floor(m)) and (m <= 16.0) else math.exp(_poch_log(z, m))
    value = (z * 0.0 + 1.0 if m == 0.0 else z * 0.0) if z == 0.0 else value
    return math.where(((z > 0.0) and (z + m > 0.0)) or ((z == 0.0) and (m >= 0.0)), value, math.nan)
