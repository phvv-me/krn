from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _zero_like[F: fp](x: F) -> F:
    """Zero for every x that is not NaN, and NaN for a NaN x; x * 0.0 would be a NaN at an infinity."""
    return math.where(x == x, 0.0, x * 1.0)
