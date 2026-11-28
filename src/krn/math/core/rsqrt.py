from ..._internals.operation import FLOAT32_64
from ...compiler.dtypes import BF16
from ...compiler.ir import Fn, Math
from ._base import F16, NV, Apple, Expr, Services, Span, Versioned, bf16, compose, f32, fp, native, operation, u16
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .bitcast import bitcast
from .constants import nan
from .fma import fma
from .sqrt import sqrt


def _rsqrt(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.RSQRT, operands, span=span)


@Versioned
@_elementwise
@native(NV, nvvm={F16: "libm.rsqrt", BF16: "libm.rsqrt"})
@compose(_rsqrt, NV, Apple, operands=FLOAT32_64)
@operation
def rsqrt[F: fp](x: F) -> F:
    """1 / sqrt(x) in the operand's own type."""
    estimate = 1.0 / sqrt(x)
    high = x * estimate
    low = fma(x, estimate, -high)
    residual = fma(-high, estimate, 1.0) - low * estimate
    refined = fma(0.5 * estimate, residual, estimate)
    return refined if (estimate - estimate == 0.0) and (estimate != 0.0) else estimate


@rsqrt.on(Apple)
def _(x: bf16):
    """The reciprocal root of a bf16 on an Apple GPU: the f32 function, rounded once."""
    word = bitcast(x, u16)
    result = rsqrt(x.to(f32)).to(x.dtype)
    if (word & 0x7F80) == 0 and (word & 0x007F) != 0:
        above = (rsqrt((word & 0x007F).to(f32) * 0.5) * 7.378697629483821e19).to(x.dtype)
        result = nan if word > 0x8000 else above
    return result
