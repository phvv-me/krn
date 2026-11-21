from ..._internals.operation import Services
from ...compiler.ir import Const, Expr, Op
from ...errors import Span


def _bit_steps(lower: Services, x: Expr, steps: tuple[tuple[int, int], ...], spread: bool, span: Span) -> Expr:
    """`x` through each (shift, mask) step: a spread shifts it left and a compaction right, ORs the moved copy into it,
    and keeps the mask's bits."""
    direction = Op.SHL if spread else Op.SHR
    for shift, mask in steps:
        moved = lower.binary(direction, x, Const(x.dtype, shift, span=span))
        x = lower.binary(Op.AND, lower.binary(Op.OR, x, moved), Const(x.dtype, mask, span=span))
    return x
