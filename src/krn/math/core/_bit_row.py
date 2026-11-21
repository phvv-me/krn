from ..._internals.operation import Builder, Services
from ...compiler.dtypes import U32
from ...compiler.ir import Expr, Intrinsic
from ...errors import Span
from ._operand_sets import Shape
from ._scalars_only import _scalars_only
from ._typed_first import _typed_first


def _bit_row(name: str, values: int) -> Builder:
    """A bit function over scalars, lowered to its `bits` row, which the printer spells on every target that lowers it.
    The first `values` operands take the type of the first operand; the rest are u32 positions or the table."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        dtype = _typed_first(name, operands, span)
        held = tuple(lower.coerce(op, dtype if index < values else U32) for index, op in enumerate(operands))
        return Intrinsic(dtype, f"bits.{name}", held, span=span)

    return lowered
