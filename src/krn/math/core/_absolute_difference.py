from ... import math
from ..._internals.operation import operation
from ...types.numbers.integer import Integer


@operation
def _absolute_difference[S: Integer](x: S, y: S) -> S:
    return math.where(x > y, x - y, y - x)
