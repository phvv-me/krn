from ..._internals.forms import Analytic
from ._base import CPU, NV, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation
from ._half_settled import _half_settled


@Analytic
@_libm
@operation
def acosh[F: fp](x: F) -> F:
    """Inverse hyperbolic cosine of x for x in [1, inf); an argument below 1 gives NaN, an infinite argument gives
    infinity, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 4 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cosh, the inverse of acosh on [0, inf).

    """
    intercepted_by_capture("math.acosh")


@acosh.on(CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic cosine of a half on a CPU, exact on every code."""
    fast = acosh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else acosh(x.to(f64)).to(x.dtype)


@acosh.on(NV)
def _(x: f16):
    """The inverse hyperbolic cosine of an f16 on an NVIDIA GPU, exact on every code."""
    fast = acosh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = acosh(x.to(f64)).to(x.dtype)
    return result
