from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .agm import agm


@operation
def ellipkm1[F: fp](p: F) -> F:
    """The complete elliptic integral K(m) at m = 1 - p, that is pi / (2 agm(1, sqrt p)), for p >= 0, which keeps its
    accuracy as p approaches zero; any other argument gives NaN. Infinity at p = 0."""
    return math.where(
        p > 0.0,
        1.5707963267948966 / agm(1.0 + p * 0.0, math.sqrt(p)),
        math.where(p == 0.0, p * 0.0 + math.inf, math.nan),
    )
