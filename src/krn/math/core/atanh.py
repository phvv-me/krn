from ..._internals.forms import Analytic
from ._base import CPU, NV, Apple, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation, u16
from ._half_settled import _half_settled
from .bitcast import bitcast


@Analytic
@_libm
@operation
def atanh[F: fp](x: F) -> F:
    """Inverse hyperbolic tangent of x for x in (-1, 1); x equal to plus or minus 1 gives plus or minus infinity, an
    argument outside [-1, 1] gives NaN, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 5 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: tanh, the inverse of atanh.

    """
    intercepted_by_capture("math.atanh")


@atanh.on(CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic tangent of a half on a CPU, exact on every code."""
    fast = atanh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else atanh(x.to(f64)).to(x.dtype)


@atanh.on(Apple)
def _(x: bf16):
    """The inverse hyperbolic tangent of a bf16 on an Apple GPU: the f32 function, rounded once."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = atanh(x.to(f32)).to(x.dtype)
    return result


@atanh.on(NV)
def _(x: f16):
    """The inverse hyperbolic tangent of an f16 on an NVIDIA GPU, exact on every code."""
    fast = atanh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = atanh(x.to(f64)).to(x.dtype)
    return result
