from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact
from ._half_once import _half_once


@Versioned
@_libm
@operation
def atan[F: fp](x: F) -> F:
    """Inverse tangent of x in radians, in (-pi/2, pi/2); an infinite argument gives plus or minus pi/2, and a NaN
    argument gives NaN."""
    intercepted_by_capture("math.atan")


atan.within(f32, precise={NV: 1.21, Apple: 3, CPU: 0.76})


@atan.on(CPU)
def _(x: f16 | bf16):
    """The arctangent of a half on a CPU, exact on every code."""
    return _half_exact(x, function=atan)


@atan.on(Apple)
def _(x: bf16):
    """The arctangent of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=atan)


@atan.on(Apple)
def _(x: f16):
    """The arctangent of an f16 on an Apple GPU: the f32 function, rounded once."""
    return atan(x.to(f32)).to(x.dtype)


@atan.on(NV)
def _(x: f16):
    """The arctangent of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=atan)
