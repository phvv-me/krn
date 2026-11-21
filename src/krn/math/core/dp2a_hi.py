from ..._internals.operation import compose, declaration, missing
from ...facts.targets import AMD, CPU, NV, Apple
from ...frontend.declarations import native_only
from ...types.numbers.integer import Integer
from ._dot_native import _dot_native
from ._dot_software import _dot_software
from ._operand_sets import DOT_OPERANDS


@compose(_dot_native("dp2a_hi"), NV, operands=DOT_OPERANDS)
@compose(_dot_software("dp2a_hi", 16, 2, 2), AMD, Apple, CPU, operands=DOT_OPERANDS)
@missing(instead="dp2a_hi takes i32 or u32 operands: convert them with .to(i32) or .to(u32)")
@declaration
def dp2a_hi[T: Integer](a: T, b: T, c: T) -> T:
    """`c` plus the two products of the 16-bit halves of `a` with bytes 2 and 3 of `b`, wrapping at the width.

    Supported on:
        NVIDIA: the `dp2a.hi` instruction; AMD, Apple and CPU: two `bfe` products; intel refused

    """
    native_only("math.dp2a_hi")
