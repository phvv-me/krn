from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._erf_step import _erf_step
from ._erfc_step import _erfc_step
from ._giles import _giles


@operation
def erfcinv[F: fp](y: F) -> F:
    """The inverse complementary error function: the x with erfc(x) = y, for 0 <= y <= 2; y = 0 gives infinity, y = 2
    gives minus infinity, and any other argument gives NaN. The estimate's tail variable -log(y (2 - y)) keeps it
    accurate as y approaches zero, and four Newton steps refine it: between one half and three halves it is
    erfinv(1 - y), refined on erf; outside it is erfc of the exact complement min(y, 2 - y), refined on log erfc.
    Measured against scipy float64 for y in [1e-6, 1.9]: max relative error 1.1e-7 in float32 on apple_m4 and 9e-8 on
    neon, and 7e-16 in float64 on neon (the test bound is 1e-6). Below about 1e-17 the estimate is too far off for four
    steps to recover full digits."""
    central = _giles(-math.log(y * (2.0 - y)), 1.0 - y)
    outer = math.abs(central)
    complement = math.where(y < 1.0, y, 2.0 - y)
    for _ in range(4):
        central = _erf_step(central, 1.0 - y)
        outer = _erfc_step(outer, complement)
    value = math.where(math.abs(y - 1.0) <= 0.5, central, math.where(y < 1.0, outer, -outer))
    return math.where(
        (y > 0.0) and (y < 2.0),
        value,
        math.where(y == 0.0, y * 0.0 + math.inf, math.where(y == 2.0, y * 0.0 - math.inf, math.nan)),
    )
