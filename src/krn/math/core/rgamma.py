from ._base import Unary, fp, math, operation
from .functions import gammasgn
from .gammaln import gammaln


@Unary
@operation
def rgamma[F: fp](x: F) -> F:
    """The reciprocal gamma function 1 / gamma(x), with its sign: zero at each non-positive integer, and it is exp of
    minus gammaln times gammasgn everywhere else; a NaN gives NaN."""
    whole = math.floor(x)
    value = gammasgn(x) * math.exp(-gammaln(x))
    return x * 0.0 if (x <= 0.0) and (x == whole) else value
