from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .gammaln import gammaln
from .gammasgn import gammasgn


@Unary
@operation
def rgamma[F: fp](x: F) -> F:
    """The reciprocal gamma function 1 / gamma(x), with its sign: zero at each non-positive integer, and it is exp of
    minus gammaln times gammasgn everywhere else; a NaN gives NaN."""
    whole = math.floor(x)
    value = gammasgn(x) * math.exp(-gammaln(x))
    return math.where((x <= 0.0) and (x == whole), x * 0.0, value)
