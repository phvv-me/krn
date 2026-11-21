from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _erfc_step[F: fp](x: F, c: F) -> F:
    """One Newton step from x >= 0 toward erfc(x) = c, taken on log(erfc), which converges from a poor estimate where a
    step on erfc does not; a step that is not finite keeps x."""
    erfc = math.erfc(x)
    stepped = x + (math.log(erfc) - math.log(c)) * erfc / (1.1283791670955126 * math.exp(-x * x))
    return math.where(math.isfinite(stepped), stepped, x)
