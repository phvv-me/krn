from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _half_turn_sign[F: fp](x: F) -> F:
    """(-1) to the power of the nearest integer to x / 180: the sign that the removed half turns leave on sine and
    cosine."""
    count = math.floor(x / 180.0 + 0.5)
    odd = count - 2.0 * math.floor(count * 0.5) != 0.0
    return x * 0.0 - 1.0 if odd else x * 0.0 + 1.0
