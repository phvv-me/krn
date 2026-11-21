from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .digamma import digamma
from .gammaln import gammaln
from .zeta import zeta


@Binary
@operation
def polygamma[F: fp](n: F, x: F) -> F:
    """The polygamma function psi^(n)(x) for an integer n >= 0 and x >= 0: digamma at n = 0, and otherwise
    (-1)**(n + 1) n! zeta(n + 1, x), which at x = 0 is an infinity of that sign, as scipy's. Any other argument gives
    NaN."""
    order = n + 1.0
    odd = math.floor(order * 0.5) * 2.0 != math.floor(order)
    sign = math.where(odd, -(n * 0.0 + 1.0), n * 0.0 + 1.0)
    factorial = math.exp(gammaln(n + 1.0))
    higher = sign * factorial * zeta(order, x)
    value = math.where(n == 0.0, digamma(x), higher)
    return math.where((n >= 0.0) and (n == math.floor(n)) and (x >= 0.0), value, math.nan)
