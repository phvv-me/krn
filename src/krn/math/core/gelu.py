from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._erfc_corrected import _erfc_corrected


@Unary
@operation
def gelu[F: fp](x: F) -> F:
    """X * Phi(x), the exact Gaussian form.

    Phi(x) is erfc(-x / sqrt(2)) / 2, which keeps its digits in the left tail, where 1 + erf cancels; `_erfc_corrected`
    corrects the rounding of the argument there."""
    return 0.5 * x * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)
