from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._erfc_corrected import _erfc_corrected


@operation
def _log_ndtr[F: fp](x: F, splitter: float, error: float) -> F:
    """log_ndtr with the splitter and the constant's rounding of the type (see `_erfc_corrected`). erfcx is insensitive
    to the rounding of its argument, so only the upper branch's erfc needs the correction."""
    lower = math.log(0.5 * math.erfcx(-x * 0.7071067811865476)) - 0.5 * x * x
    upper = math.log1p(-0.5 * _erfc_corrected(x, splitter, error))
    return math.where(x < 0.0, lower, upper)


@Unary
@operation
def log_ndtr[F: fp](x: F) -> F:
    """The natural log of ndtr, finite far into the lower tail: below zero it is log(erfcx(-x / sqrt 2) / 2) - x**2 / 2,
    and above zero log1p(-erfc(x / sqrt 2) / 2). Measured on apple_m4 in float32 against scipy float64: max relative
    error 3e-7 on x in [-40, 40] (the test asserts 2e-5 relative, with an absolute floor of 1e-6)."""
    return _log_ndtr(x, 4097.0, 1.2101617104478969e-08)
