from ..._internals.operation import declaration, missing
from ...facts.targets import AMD
from ._base import CPU, NV, Apple, Integer, compose, intercepted_by_capture, u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_FIELD_OPERANDS


@compose(_bit_row("bfe", 1), NV, AMD, Apple, CPU, operands=BIT_FIELD_OPERANDS)
@missing(instead="bfe takes a u32, i32, u64 or i64 operand: convert the operand with .to(...) to one of those types")
@declaration
def bfe[T: Integer](x: T, pos: u32, length: u32) -> T:
    """Bit field extract: `length` bits of `x` from bit `pos`, sign-extended for a signed type."""
    intercepted_by_capture("math.bfe")
