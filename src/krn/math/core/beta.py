from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .betaln import betaln


@Binary
@operation
def beta[F: fp](a: F, b: F) -> F:
    """The beta function gamma(a) * gamma(b) / gamma(a + b) for a > 0 and b > 0, as exp of betaln; a zero operand with
    the other not negative gives plus infinity, as scipy's, and any other argument gives NaN."""
    return math.exp(betaln(a, b))
