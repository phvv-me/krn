from ..._internals.operation import compose, operation
from ...compiler.dtypes import INTEGERS
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import fp
from ...types.numbers.integer import Integer, Packed
from ._average import _average
from ._general import _general


@compose(_general("avg", _average), Target, operands=INTEGERS)
@operation
def avg[S: Integer | fp | Packed](a: S, b: S) -> S:
    """Mean of a and b rounded half up, floor((a + b + 1) / 2), so no intermediate sum can overflow. Per lane for packed
    words; a signed lane rounds half up too, where NVIDIA's signed SIMD average rounds ties away from zero.

    .. versionadded:: 0.0.1

    Supported on (generated):
        NVIDIA: sm_80+ composed (8 instructions), 6 of 16 operand types native or refused
        Apple: apple_m1+ composed (6 instructions), 8 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions), 4 of 16 operand types refused
        CPU: avx2+ composed (136 instructions), 4 of 16 operand types refused
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.avg")
