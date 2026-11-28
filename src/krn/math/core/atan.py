from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation, u16
from ._half_settled import _half_settled
from .bitcast import bitcast


@Versioned
@_libm
@operation
def atan[F: fp](x: F) -> F:
    """Inverse tangent of x in radians, in (-pi/2, pi/2); an infinite argument gives plus or minus pi/2, and a NaN
    argument gives NaN.

    Accuracy, vendor figures: Apple 5 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: atan2, which takes the quadrant from both of its arguments.

    """
    intercepted_by_capture("math.atan")


@atan.on(CPU)
def _(x: f16 | bf16):
    """The arctangent of a half on a CPU, exact on every code."""
    fast = atan(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else atan(x.to(f64)).to(x.dtype)


@atan.on(Apple)
def _(x: bf16):
    """The arctangent of a bf16 on an Apple GPU: the f32 function, rounded once."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = atan(x.to(f32)).to(x.dtype)
    return result


@atan.on(Apple)
def _(x: f16):
    """The arctangent of an f16 on an Apple GPU: the f32 function, rounded once."""
    return atan(x.to(f32)).to(x.dtype)


@atan.on(NV)
def _(x: f16):
    """The arctangent of an f16 on an NVIDIA GPU, exact on every code."""
    fast = atan(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = atan(x.to(f64)).to(x.dtype)
    return result
