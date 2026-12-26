from ..._internals.operation import declaration, missing
from ._base import LOWERED, compose, intercepted_by_capture, u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_WORD_OPERANDS


@compose(_bit_row("lop3", 3), *LOWERED, operands=BIT_WORD_OPERANDS)
@missing(instead="lop3 takes u32 operands and a capture-time integer table: pass the table as an integer literal")
@declaration
def lop3(a: u32, b: u32, c: u32, table: int) -> u32:
    """Any bitwise function of `a`, `b` and `c`, chosen by the capture-time integer `table`.

    Its low eight bits give the result bit for each combination of the three input bits."""
    intercepted_by_capture("math.lop3")
