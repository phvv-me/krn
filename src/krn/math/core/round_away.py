from ...compiler.dtypes import F32, F64
from ._base import INTEGERS, NV, Target, Unary, compose, fp, native, operation
from ._identity import _identity
from .copysign import copysign
from .trunc import trunc


@Unary
@compose(_identity, Target, operands=INTEGERS)
@native(NV, nvvm={F32: "libm.round", F64: "libm.round"})
@operation
def round_away[F: fp](x: F) -> F:
    """Round half away from zero, keeping a float's type; an integer is already whole. Ties go away from zero, as C's
    `round` and libdevice's round do; `round` rounds ties to even."""
    whole = trunc(x)
    gap = x - whole
    sign = copysign(1.0, x)
    return whole + sign if (-gap if gap < 0.0 else gap) >= 0.5 else whole
