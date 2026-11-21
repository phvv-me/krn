from ..._internals.forms import Predicate
from ..._internals.operation import FLOAT32_64, Services, compose, operation
from ...compiler.dtypes import U1
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Const, Expr, Op
from ...errors import Span
from ...facts.targets import NV, Apple
from ...types.numbers.floating import fp
from ...types.numbers.integer import u1
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise


def _isfinite(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`x - x` is zero for a finite x and NaN for an infinite or NaN one, so it is zero exactly when x is finite."""
    x = operands[0]
    difference = BinaryNode(_lanes(x.dtype, shape), Op.SUB, x, x, span=span)
    return BinaryNode(_lanes(U1, shape), Op.EQ, difference, Const(x.dtype, 0.0, span=span), span=span)


@Predicate
@_elementwise
@compose(_isfinite, NV, Apple, operands=FLOAT32_64)
@operation
def isfinite[F: fp](x: F) -> u1:
    """Test IEEE finiteness without an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (math predicate or intrinsic needs an f32 or f64 scalar, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return u1((x - x) == 0)
