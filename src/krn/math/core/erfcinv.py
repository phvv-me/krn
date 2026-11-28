from ._base import fp, math, operation
from ._erf_step import _erf_step
from ._erfc_step import _erfc_step
from ._giles import _giles


@operation
def erfcinv[F: fp](y: F) -> F:
    """The inverse complementary error function: the x with erfc(x) = y, for 0 <= y <= 2; y = 0 gives infinity, y = 2
    gives minus infinity, and any other argument gives NaN."""
    central = _giles(-math.log(y * (2.0 - y)), 1.0 - y)
    outer = math.abs(central)
    complement = y if y < 1.0 else 2.0 - y
    for _ in range(4):
        central = _erf_step(central, 1.0 - y)
        outer = _erfc_step(outer, complement)
    value = central if math.abs(y - 1.0) <= 0.5 else outer if y < 1.0 else -outer
    return (
        value
        if (y > 0.0) and (y < 2.0)
        else y * 0.0 + math.inf
        if y == 0.0
        else math.where(y == 2.0, y * 0.0 - math.inf, math.nan)
    )
