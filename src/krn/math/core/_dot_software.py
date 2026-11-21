from ..._internals.operation import Builder, Services
from ...compiler.dtypes import U32, Dtype
from ...compiler.ir import Const, Expr, Intrinsic, Op
from ...errors import Span
from ._operand_sets import Shape
from ._scalars_only import _scalars_only
from ._typed_first import _typed_first


def _field(dtype: Dtype, value: Expr, pos: int, length: int, span: Span) -> Expr:
    """`length` bits of `value` from bit `pos`, sign-extended for a signed type: the `bits.bfe` row."""
    return Intrinsic(dtype, "bits.bfe", (value, Const(U32, pos, span=span), Const(U32, length, span=span)), span=span)


def _dot_software(name: str, width: int, count: int, start: int) -> Builder:
    """`c` plus `count` products: a `width`-bit field of `a` times an 8-bit field of `b` from byte `start` on.
    Each field is read by `bits.bfe`, which extends it by the signedness of the type, and the sums wrap at the width."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        dtype = _typed_first(name, operands, span)
        a, b, c = (lower.coerce(op, dtype) for op in operands)
        total = c
        for i in range(count):
            product = lower.binary(
                Op.MUL, _field(dtype, a, width * i, width, span), _field(dtype, b, 8 * (i + start), 8, span)
            )
            total = lower.binary(Op.ADD, total, product)
        return total

    return lowered
