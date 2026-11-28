from ...types.numbers.integer import Packed
from ._base import INTEGERS, Integer, Target, compose, fp, intercepted_by_capture, operation
from ._general import _general
from ._saturating_sub import _saturating_sub


@compose(_general("saturating_sub", _saturating_sub), Target, operands=INTEGERS)
@operation
def saturating_sub[S: Integer | fp | Packed](a: S, b: S) -> S:
    """Difference clamped to the type's range, per lane for packed words; signedness comes from the element type."""
    intercepted_by_capture("math.saturating_sub")
