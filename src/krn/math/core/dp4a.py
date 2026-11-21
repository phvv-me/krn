from ..._internals.operation import compose, declaration, missing
from ...facts.targets import AMD, CPU, NV, Apple
from ...frontend.declarations import native_only
from ...types.numbers.integer import Integer
from ._dot_native import _dot_native
from ._dot_software import _dot_software
from ._operand_sets import DOT_OPERANDS


@compose(_dot_native("dp4a"), NV, operands=DOT_OPERANDS)
@compose(_dot_software("dp4a", 8, 4, 0), AMD, Apple, CPU, operands=DOT_OPERANDS)
@missing(instead="dp4a takes i32 or u32 operands: convert them with .to(i32) or .to(u32)")
@declaration
def dp4a[T: Integer](a: T, b: T, c: T) -> T:
    """`c` plus the sum of four byte products of `a` and `b`, signed for i32 and unsigned for u32; wraps at the width.

    Supported on:
        NVIDIA: the `dp4a` instruction; AMD, Apple and CPU: four `bfe` byte products; intel refused

    """
    native_only("math.dp4a")
