from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _erf_step[F: fp](x: F, a: F) -> F:
    """One Newton step from x toward erf(x) = a, for |a| up to one half, where erf resolves the step; a step that is
    not finite keeps x."""
    stepped = x - (math.erf(x) - a) / (1.1283791670955126 * math.exp(-x * x))
    return math.where(math.isfinite(stepped), stepped, x)
