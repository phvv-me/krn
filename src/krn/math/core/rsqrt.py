from ..._internals.forms import Versioned
from ..._internals.operation import FLOAT32_64, Services, compose, native, operation
from ...compiler.dtypes import BF16, F16
from ...compiler.ir import Expr, Fn, Math
from ...errors import Span
from ...facts.targets import NV, Apple
from ...types.numbers.floating import bf16, f32, fp
from ...types.numbers.integer import u16
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .bitcast import bitcast
from .constants import nan
from .fma import fma
from .sqrt import sqrt
from .where import where


def _rsqrt(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.RSQRT, operands, span=span)


@Versioned
@_elementwise
@native(NV, nvvm={F16: "libm.rsqrt", BF16: "libm.rsqrt"})  # `hrsqrt` of the CUDA headers
@compose(_rsqrt, NV, Apple, operands=FLOAT32_64)
@operation
def rsqrt[F: fp](x: F) -> F:
    """1 / sqrt(x) in the operand's own type. The quotient of one by the root rounds twice, up to 1.49 ULP, so it is
    corrected by one Newton step on its exact residual 1 - x r**2, which 2 fused products hold in 2 floats: the
    result is then within 0.5 ULP in float32 over the 4,159,504 points of the sweep of the tests, on neon and on
    avx2. The NVIDIA and Apple rows are their own forms and do not use this body.

    A negative x returns NaN, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (rsqrt needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    estimate = 1.0 / sqrt(x)
    high = x * estimate
    low = fma(x, estimate, -high)
    residual = fma(-high, estimate, 1.0) - low * estimate
    refined = fma(0.5 * estimate, residual, estimate)
    # a zero, an infinity and a NaN estimate are the answer already, and their residual is no number
    return where((estimate - estimate == 0.0) and (estimate != 0.0), refined, estimate)


@rsqrt.specialize(target=Apple)
def _(x: bf16):
    """The reciprocal root of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero, so a subnormal x is read from its bits as a count of 2**-133: its
    reciprocal root is that of half the count, times 2**66, and a NaN below zero."""
    word = bitcast(x, u16)
    result = rsqrt(x.to(f32)).to(x.dtype)
    if (word & 0x7F80) == 0 and (word & 0x007F) != 0:  # a subnormal x; a branch keeps the other values as they are
        above = (rsqrt((word & 0x007F).to(f32) * 0.5) * 7.378697629483821e19).to(x.dtype)
        result = where(word > 0x8000, nan, above)
    return result
