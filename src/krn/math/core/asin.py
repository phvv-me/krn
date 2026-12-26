from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact
from ._half_once import _half_once


@Versioned
@_libm
@operation
def asin[F: fp](x: F) -> F:
    """Inverse sine of x in radians, for x in [-1, 1]; an argument outside it gives NaN, and a NaN argument gives
    NaN."""
    intercepted_by_capture("math.asin")


asin.within(f32, precise={NV: 1.38, Apple: 2.9, CPU: 0.87})


@asin.on(CPU)
def _(x: f16 | bf16):
    """The arcsine of a half on a CPU, exact on every code."""
    return _half_exact(x, function=asin)


@asin.on(Apple)
def _(x: bf16):
    """The arcsine of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=asin)


@asin.on(NV)
def _(x: f16):
    """The arcsine of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=asin)
