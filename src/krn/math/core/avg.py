from ...types.numbers.integer import Packed
from ._average import _average
from ._base import INTEGERS, Integer, Target, compose, fp, intercepted_by_capture, operation
from ._general import _general


@compose(_general("avg", _average), Target, operands=INTEGERS)
@operation
def avg[S: Integer | fp | Packed](a: S, b: S) -> S:
    """Mean of a and b rounded half up, floor((a + b + 1) / 2), so no intermediate sum can overflow. Per lane for packed
    words; a signed lane rounds half up too, where NVIDIA's signed SIMD average rounds ties away from zero."""
    intercepted_by_capture("math.avg")
