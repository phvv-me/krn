"""The normal distribution functions and the logistic and logit functions of scipy.special, as plain krn code over
erfc, erfcx, erfcinv and softplus. ndtr is 0.5 erfc(-x / sqrt 2); log_ndtr uses erfcx below zero, so its tail stays
finite where ndtr underflows; ndtri is -sqrt 2 erfcinv(2 p), and ndtri_exp composes it with exp."""

from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._erfc_corrected import _erfc_corrected


@Unary
@operation
def ndtr[F: fp](x: F) -> F:
    """The standard normal cumulative distribution function Phi(x) = erfc(-x / sqrt 2) / 2; NaN gives NaN. Measured on
    apple_m4 in float32 against scipy float64: max relative error 2e-7 on x in [-9, 9] (the test bound is 1e-5)."""
    return 0.5 * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)
