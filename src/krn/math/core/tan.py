from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ...types.numbers.integer import u16
from ._cos_dd import _cos_dd
from ._half_settled import _half_settled
from ._reduce import _reduce
from ._sin_dd import _sin_dd
from ._two_prod import _two_prod
from .bitcast import bitcast
from .where import where


@kernel
def _div_dd[F: fp](ah: F, al: F, bh: F, bl: F) -> F:
    """(ah + al) / (bh + bl): the leading quotient, corrected by the exact product error of that quotient."""
    q1 = ah / bh
    ph, pl = _two_prod(q1, bh)
    r = ((ah - ph) - pl) + (al - q1 * bl)
    return q1 + r / bh


@kernel
def _tan_composed[F: fp](x: F) -> F:
    """tan(x) for |x| > 2**13 (the guard's composed body): sin over cos, or -cos over sin in the odd quadrants, as a
    double-float quotient."""
    ax = where(x < 0.0, -x, x)
    n, rh, rl = _reduce(ax)
    sh, sl = _sin_dd(rh, rl)
    ch, cl = _cos_dd(rh, rl)
    res = where((n & 1) == 0, _div_dd(sh, sl, ch, cl), -_div_dd(ch, cl, sh, sl))
    return where(x < 0.0, -res, res)


@Versioned
@_libm
@operation
def tan[F: fp](x: F) -> F:
    """Tangent of x in radians, correctly rounded where libm is; an infinite argument and a NaN argument give NaN.

    Measured on apple_m4, exhaustive over both signs from 2**13 up to the largest finite f32: the composed body, a
    double-float quotient of its sine and cosine, 1.328 ULP worst, at x = 1.5635106329974302e25 (bits 0x694eedcd).
    Below 2**13 the precise row, at most 4.91 ULP over the full range. On apple_m4 a float32 call emits the
    subnormal-flush PrecisionWarning, as atan and sinpi do: the composed body's own arithmetic is the reason, and its
    inputs above 2**13 are never subnormal.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (`libm.tan` accepts f32, f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.tan")


@tan.specialize(target=CPU)
def _(x: f16 | bf16):
    """The tangent of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = tan(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else tan(x.to(f64)).to(x.dtype)


@tan.specialize(target=Apple)
def _(x: bf16):
    """The tangent of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero. This function of a subnormal x rounds to x itself, so x is returned as it
    is, by a branch: a select of 2 bf16 values there reads a subnormal one as zero."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:  # a branch, not a select
        result = tan(x.to(f32)).to(x.dtype)
    return result


@tan.specialize(target=Apple)
def _(x: f16):
    """The tangent of an f16 on an Apple GPU: the f32 function, rounded once.

    Metal's own half function is one place off at 2,280 of the 65,536 codes; this one is at 8."""
    return tan(x.to(f32)).to(x.dtype)


@tan.specialize(target=NV)
def _(x: f16):
    """The tangent of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = tan(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = tan(x.to(f64)).to(x.dtype)
    return result
