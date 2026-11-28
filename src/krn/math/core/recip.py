from ..._internals.forms import Rounded
from ..._internals.operation import FLOAT32_64
from ...compiler.ir import Fn, Math
from ._base import NV, Apple, Expr, Services, Span, bf16, compose, f32, fp, operation, u16
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .bitcast import bitcast


def _recip(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.RECIPROCAL, operands, span=span)


@Rounded
@_elementwise
@compose(_recip, NV, Apple, operands=FLOAT32_64)
@operation
def recip[F: fp](x: F) -> F:
    """IEEE 1 / x, correctly rounded; 1 / 0 returns infinity, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (reciprocal needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return 1.0 / x


@recip.on(Apple)
def _(x: bf16):
    """The reciprocal of a bf16 on an Apple GPU: the f32 function, rounded once."""
    word = bitcast(x, u16)
    result = recip(x.to(f32)).to(x.dtype)
    if (word & 0x7F80) == 0 and (word & 0x007F) != 0:
        above = (1.0 / (word & 0x007F).to(f32) * 7.378697629483821e19 * 1.4757395258967641e20).to(x.dtype)
        result = -above if word > 0x8000 else above
    return result
