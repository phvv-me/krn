from collections.abc import Callable, Sequence

from ..._internals.operation import Builder, Services
from ...compiler.ir import Expr
from ...errors import CaptureError, Span
from ._operand_sets import Lanes, Shape
from ._scalars_only import _scalars_only


def _hold(lower: Services, operands: Sequence[Expr]) -> tuple[Expr, ...]:
    """Each operand held in a variable and read through it, under the names the general functions have always given."""
    names = ("_lhs", "_rhs") if len(operands) == 2 else ("_operand",)
    return tuple(lower.hold(value, name) for value, name in zip(operands, names, strict=True))


def _general(name: str, build: Lanes, guard: Callable[[Services, Sequence[Expr], Span], None] | None = None) -> Builder:
    """A general function on scalars. Its operands are held, a tile is refused by name, and two operands must share one
    type. `guard` runs its failure checks on the held operands before the value is built."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        if len(operands) == 2 and operands[0].dtype != operands[1].dtype:
            got = f"{operands[0].dtype} and {operands[1].dtype}"
            raise CaptureError(span, f"`{name}` needs operands of one type, got {got}")
        held = _hold(lower, operands)
        if guard is not None:
            guard(lower, held, span)
        return build(held, span)

    return lowered
