from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation, u16
from ._half_settled import _half_settled
from .bitcast import bitcast


@Versioned
@_libm
@operation
def sinh[F: fp](x: F) -> F:
    """Hyperbolic sine of x; an infinite argument gives infinity with its sign, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: asinh, the inverse of sinh.

    """
    intercepted_by_capture("math.sinh")


@sinh.on(CPU)
def _(x: f16 | bf16):
    """The hyperbolic sine of a half on a CPU, exact on every code."""
    fast = sinh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else sinh(x.to(f64)).to(x.dtype)


@sinh.on(Apple)
def _(x: bf16):
    """The hyperbolic sine of a bf16 on an Apple GPU: the f32 function, rounded once."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = sinh(x.to(f32)).to(x.dtype)
    return result


@sinh.on(NV)
def _(x: f16):
    """The hyperbolic sine of an f16 on an NVIDIA GPU, exact on every code."""
    fast = sinh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = sinh(x.to(f64)).to(x.dtype)
    return result
