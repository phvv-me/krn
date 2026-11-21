from ..._internals.operation import compose, declaration, missing
from ...facts.targets import AMD, CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...types import u32
from ._bit_row import _bit_row
from ._operand_sets import BIT_WORD_OPERANDS


@compose(_bit_row("funnelshift_rc", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="funnelshift_rc takes u32 operands: convert them with .to(u32)")
@declaration
def funnelshift_rc(lo: u32, hi: u32, shift: u32) -> u32:
    """The low word of `hi:lo` shifted right, with the shift clamped to 32.

    Supported on (generated):
        NVIDIA: sm_80+ native
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.funnelshift_rc")
