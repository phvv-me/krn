from ...types.numbers.integer import Packed
from ._base import INTEGERS, Integer, Target, compose, fp, intercepted_by_capture, operation
from ._general import _general
from ._saturating_add import _saturating_add


@compose(_general("saturating_add", _saturating_add), Target, operands=INTEGERS)
@operation
def saturating_add[S: Integer | fp | Packed](a: S, b: S) -> S:
    """Sum clamped to the range of the type, per lane for packed words; signedness comes from the element type."""
    intercepted_by_capture("math.saturating_add")
