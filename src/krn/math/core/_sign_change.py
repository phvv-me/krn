from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _sign_change[F: fp](before: F, after: F) -> F:
    """1 where the sign flips between two consecutive values of a Sturm sequence (negative against non-negative), else
    0."""
    flipped = ((before < 0.0) and (after >= 0.0)) or ((before >= 0.0) and (after < 0.0))
    return math.where(flipped, before * 0.0 + 1.0, before * 0.0)
