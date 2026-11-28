from ..._internals.operation import declaration, missing
from ...facts.targets import AMD
from ._base import CPU, NV, Apple, Integer, compose, intercepted_by_capture, u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_INSERT_OPERANDS


@compose(_bit_row("bfi", 2), NV, AMD, Apple, CPU, operands=BIT_INSERT_OPERANDS)
@missing(instead="bfi takes u32 or u64 operands: convert them with .to(u32) or .to(u64)")
@declaration
def bfi[T: Integer](insert: T, base: T, pos: u32, length: u32) -> T:
    """Bit field insert: the low `length` bits of `insert` placed at bit `pos` of `base`."""
    intercepted_by_capture("math.bfi")
