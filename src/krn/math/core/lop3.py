from ..._internals.operation import compose, declaration, missing
from ...facts.targets import AMD, CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...types import u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_WORD_OPERANDS


@compose(_bit_row("lop3", 3), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="lop3 takes u32 operands and a capture-time integer table: pass the table as an integer literal")
@declaration
def lop3(a: u32, b: u32, c: u32, table: int) -> u32:
    """Any bitwise function of `a`, `b` and `c`, chosen by the capture-time integer `table`: its low eight bits give the
    result bit for each combination of the three input bits.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.lop3")
