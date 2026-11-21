from ..._internals.operation import Services
from ...compiler.ir import Expr
from ...errors import Span
from ._operand_sets import Shape


def _identity(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """The operand itself: an unsigned integer is its own magnitude, and an integer is already whole."""
    return operands[0]
