from ..._internals.forms import Unary
from ..._internals.operation import compose, native, operation
from ...compiler.dtypes import F32, F64, INTEGERS
from ...facts.targets import NV, Target
from ...types.numbers.floating import fp
from ._identity import _identity
from .copysign import copysign
from .trunc import trunc
from .where import where


@Unary
@compose(_identity, Target, operands=INTEGERS)
@native(NV, nvvm={F32: "libm.round", F64: "libm.round"})
@operation
def round_away[F: fp](x: F) -> F:
    """Round half away from zero, keeping a float's type; an integer is already whole. Ties go away from zero, as C's
    `round` and libdevice's round do; `round` rounds ties to even. NVIDIA uses libdevice's round, and every other
    target computes the composite: the truncation, moved one step away from zero when it is half a unit or more from
    x. Apple's Metal round gives +0 for a negative x that rounds to zero, so Apple takes the composite, which keeps
    the sign."""
    whole = trunc(x)
    gap = x - whole
    sign = copysign(1.0, x)  # +-1 with x's sign, signed zero included
    return where(where(gap < 0.0, -gap, gap) >= 0.5, whole + sign, whole)
