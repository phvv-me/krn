from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _is_integer[F: fp](x: F) -> F:
    return math.where(x == math.floor(x), x * 0.0 + 1.0, x * 0.0)
