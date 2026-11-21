from ..._internals.operation import compose, declaration, missing
from ...facts.targets import AMD, CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...types import u32
from ...types.numbers.integer import Integer
from ._bit_row import _bit_row
from ._operand_sets import BIT_INSERT_OPERANDS


@compose(_bit_row("bfi", 2), NV, AMD, Apple, CPU, operands=BIT_INSERT_OPERANDS)
@missing(instead="bfi takes u32 or u64 operands: convert them with .to(u32) or .to(u64)")
@declaration
def bfi[T: Integer](insert: T, base: T, pos: u32, length: u32) -> T:
    """Bit field insert: the low `length` bits of `insert` placed at bit `pos` of `base`.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.bfi")
