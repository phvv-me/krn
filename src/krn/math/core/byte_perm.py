from ..._internals.operation import declaration, missing
from ._base import LOWERED, compose, intercepted_by_capture, u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_WORD_OPERANDS


@compose(_bit_row("byte_perm", 2), *LOWERED, operands=BIT_WORD_OPERANDS)
@missing(instead="byte_perm takes u32 operands: convert them with .to(u32)")
@declaration
def byte_perm(x: u32, y: u32, selector: u32) -> u32:
    """Byte permute: the nibbles of `selector` pick each result byte among the eight of `x` and `y`."""
    intercepted_by_capture("math.byte_perm")
