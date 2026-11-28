from ..._internals.forms import Analytic
from ._base import CPU, NV, Apple, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation, u16
from ._half_settled import _half_settled
from .bitcast import bitcast


@Analytic
@_libm
@operation
def asinh[F: fp](x: F) -> F:
    """Inverse hyperbolic sine of x; an infinite argument gives infinity with its sign, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: sinh, the inverse of asinh.

    """
    intercepted_by_capture("math.asinh")


@asinh.on(CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic sine of a half on a CPU, exact on every code."""
    fast = asinh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else asinh(x.to(f64)).to(x.dtype)


@asinh.on(Apple)
def _(x: bf16):
    """The inverse hyperbolic sine of a bf16 on an Apple GPU: the f32 function, rounded once."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = asinh(x.to(f32)).to(x.dtype)
    return result


@asinh.on(NV)
def _(x: f16):
    """The inverse hyperbolic sine of an f16 on an NVIDIA GPU, exact on every code."""
    fast = asinh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = asinh(x.to(f64)).to(x.dtype)
    return result
