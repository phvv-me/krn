from ..._internals.operation import Services
from ...compiler.ir import Const, Expr, Op
from ...errors import CaptureError, Span
from ._bit_steps import _bit_steps
from ._operand_sets import BIT_SPREAD, WIDER, Shape


def _interleave_bits(lower: Services, operands: tuple[Expr, ...], _shape: Shape, span: Span) -> Expr:
    """`even` spread into the even bits of the wider type, and `odd` spread into the odd bits."""
    even, odd = operands
    if even.dtype != odd.dtype:
        raise CaptureError(span, f"`interleave_bits` needs operands of one type, got {even.dtype} and {odd.dtype}")
    wide = WIDER[even.dtype]
    spread = [_bit_steps(lower, lower.convert(wide, value), BIT_SPREAD[even.dtype], True, span) for value in operands]
    return lower.binary(Op.OR, spread[0], lower.binary(Op.SHL, spread[1], Const(wide, 1, span=span)))
