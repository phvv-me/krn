from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _laguerre_start[F: fp](alpha: F, x: F) -> F:
    """The orthonormal start p_0 = 1 / sqrt(Gamma(alpha + 1)) for the weight x**alpha e**(-x)."""
    return x * 0.0 + 1.0 / math.sqrt(math.gamma(alpha + 1.0))
