from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rc import _carlson_rc


@operation
def elliprc[F: fp](x: F, y: F) -> F:
    """Carlson's degenerate integral RC(x, y) = RF(x, y, y), for x >= 0 and y > 0; any other argument gives NaN."""
    return math.where((x >= 0.0) and (y > 0.0), _carlson_rc(x, y), math.nan)
