from ..._internals.operation import Builder, Services
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Expr, Op
from ...errors import CaptureError, Span
from ._lanes import _lanes
from ._operand_sets import Shape


def _exact(name: str, op: Op) -> Builder:
    """`a op b` on integers of one type, with the overflow checks of its `checked_*` form. Scalars and tiles alike."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        a, b = operands
        if a.dtype != b.dtype:
            raise CaptureError(span, f"`{name}` needs operands of one type, got {a.dtype} and {b.dtype}")
        return lower.checked(BinaryNode(_lanes(a.dtype, shape), op, a, b, span=span), explicit=True)

    return lowered
