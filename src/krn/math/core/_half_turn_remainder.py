from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _half_turn_remainder[F: fp](x: F) -> F:
    """x reduced modulo 180 into [-90, 90] degrees: x minus 180 times the nearest integer, exact near a multiple."""
    return x - 180.0 * math.floor(x / 180.0 + 0.5)
