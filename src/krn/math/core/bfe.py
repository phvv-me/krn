from ..._internals.operation import compose, declaration, missing
from ...facts.targets import AMD, CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...types import u32
from ...types.numbers.integer import Integer
from ._bit_row import _bit_row
from ._operand_sets import BIT_FIELD_OPERANDS


@compose(_bit_row("bfe", 1), NV, AMD, Apple, CPU, operands=BIT_FIELD_OPERANDS)
@missing(instead="bfe takes a u32, i32, u64 or i64 operand: convert the operand with .to(...) to one of those types")
@declaration
def bfe[T: Integer](x: T, pos: u32, length: u32) -> T:
    """Bit field extract: `length` bits of `x` from bit `pos`, sign-extended for a signed type.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.bfe")
