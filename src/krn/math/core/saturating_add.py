from functools import partial

from ...types.numbers.integer import Packed
from ._base import INTEGERS, Integer, Op, Target, compose, fp, intercepted_by_capture, operation
from ._general import _general
from ._saturating import saturated


@compose(_general("saturating_add", partial(saturated, Op.ADD)), Target, operands=INTEGERS)
@operation
def saturating_add[S: Integer | fp | Packed](a: S, b: S) -> S:
    """The sum clamped to the type's range, lane by lane for packed words."""
    intercepted_by_capture("math.saturating_add")
