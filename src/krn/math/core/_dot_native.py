from ..._internals.operation import Builder, Services
from ...compiler.ir import Expr, Intrinsic
from ...errors import Span
from ._operand_sets import Shape
from ._scalars_only import _scalars_only
from ._typed_first import _typed_first


def _dot_native(name: str) -> Builder:
    """The NVIDIA dot product of three operands of one type: a `simd` row the NVVM printer spells idp4a or idp2a."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        dtype = _typed_first(name, operands, span)
        return Intrinsic(dtype, f"simd.{name}", tuple(lower.coerce(op, dtype) for op in operands), span=span)

    return lowered
