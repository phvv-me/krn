from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._beta_stirling import _beta_stirling


@operation
def _poch_log[F: fp](z: F, m: F) -> F:
    """log(gamma(z + m) / gamma(z)) for z > 0 and z + m > 0, as m log z + (z + m - 1/2) log1p(m / z) - m plus the
    Stirling remainders c(z + m) - c(z) (see _beta_stirling), so the large logarithms of gamma never meet. Where m / z
    is near minus one, log1p would keep no digits of z + m, so the ratio (z + m) / z is taken there."""
    near = math.abs(m) < 0.5 * z
    ratio = math.where(near, math.log1p(m / z), math.log((z + m) / z))
    return m * math.log(z) + (z + m - 0.5) * ratio - m + _beta_stirling(z + m) - _beta_stirling(z)


@Binary
@operation
def poch[F: fp](z: F, m: F) -> F:
    """The Pochhammer symbol gamma(z + m) / gamma(z) for z > 0 and z + m > 0, and as scipy's for z = 0 (1 at m = 0, 0
    above); any other argument gives NaN. A whole m from 0 to 16 is the product of the factors z + k, each rounded once,
    so its relative error stays below 16 eps; any other m is the exp of _poch_log, whose error grows with the size of
    the logarithm of the result."""
    product = z * 0.0 + 1.0
    for k in range(16):
        product = math.where(m > k, product * (z + k), product)
    value = math.where((m >= 0.0) and (m == math.floor(m)) and (m <= 16.0), product, math.exp(_poch_log(z, m)))
    value = math.where(z == 0.0, math.where(m == 0.0, z * 0.0 + 1.0, z * 0.0), value)
    return math.where(((z > 0.0) and (z + m > 0.0)) or ((z == 0.0) and (m >= 0.0)), value, math.nan)
