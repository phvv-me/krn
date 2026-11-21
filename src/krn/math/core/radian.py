from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def radian[F: fp](d: F, m: F, s: F) -> F:
    """The angle of d degrees, m minutes and s seconds in radians: (d + m / 60 + s / 3600) pi / 180. The test bound is
    relative 1e-6 with an absolute floor of 1e-6, over d in [-180, 180] and m, s in [0, 60)."""
    return (d + m / 60.0 + s / 3600.0) * 0.017453292519943295
