from ._base import Expr, Services, Span
from ._operand_sets import Shape


def _identity(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """The operand itself: an unsigned integer is its own magnitude, and an integer is already whole."""
    return operands[0]
