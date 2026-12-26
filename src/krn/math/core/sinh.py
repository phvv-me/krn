from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact
from ._half_once import _half_once


@Versioned
@_libm
@operation
def sinh[F: fp](x: F) -> F:
    """Hyperbolic sine of x; an infinite argument gives infinity with its sign, and a NaN argument gives NaN."""
    intercepted_by_capture("math.sinh")


sinh.within(f32, precise={NV: 3, Apple: 3.3, CPU: 1.88})


@sinh.on(CPU)
def _(x: f16 | bf16):
    """The hyperbolic sine of a half on a CPU, exact on every code."""
    return _half_exact(x, function=sinh)


@sinh.on(Apple)
def _(x: bf16):
    """The hyperbolic sine of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=sinh)


@sinh.on(NV)
def _(x: f16):
    """The hyperbolic sine of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=sinh)
