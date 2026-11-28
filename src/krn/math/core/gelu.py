from ._base import Unary, fp, operation
from ._erfc_corrected import _erfc_corrected


@Unary
@operation
def gelu[F: fp](x: F) -> F:
    """X * Phi(x), the exact Gaussian form."""
    return 0.5 * x * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)
