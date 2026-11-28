from ._base import CPU, NV, Versioned, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation
from ._half_settled import _half_settled


@Versioned
@_libm
@operation
def cosh[F: fp](x: F) -> F:
    """Hyperbolic cosine of x; an infinite argument gives +infinity, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: acosh, the inverse of cosh on [1, inf).

    """
    intercepted_by_capture("math.cosh")


@cosh.on(CPU)
def _(x: f16 | bf16):
    """The hyperbolic cosine of a half on a CPU, exact on every code."""
    fast = cosh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else cosh(x.to(f64)).to(x.dtype)


@cosh.on(NV)
def _(x: f16):
    """The hyperbolic cosine of an f16 on an NVIDIA GPU, exact on every code."""
    fast = cosh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = cosh(x.to(f64)).to(x.dtype)
    return result
