from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _is_integer[F: fp](x: F) -> F:
    return x * 0.0 + 1.0 if x == math.floor(x) else x * 0.0
