from ..._internals.operation import declaration, missing
from ...facts.targets import AMD
from ._base import CPU, NV, Apple, compose, intercepted_by_capture, u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_WORD_OPERANDS


@compose(_bit_row("funnelshift_rc", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="funnelshift_rc takes u32 operands: convert them with .to(u32)")
@declaration
def funnelshift_rc(lo: u32, hi: u32, shift: u32) -> u32:
    """The low word of `hi:lo` shifted right, with the shift clamped to 32."""
    intercepted_by_capture("math.funnelshift_rc")
