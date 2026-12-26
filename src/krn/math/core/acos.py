from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact


@Versioned
@_libm
@operation
def acos[F: fp](x: F) -> F:
    """Inverse cosine of x in radians, in [0, pi], for x in [-1, 1]; an argument outside it gives NaN, and a NaN
    argument gives NaN."""
    intercepted_by_capture("math.acos")


acos.within(f32, precise={NV: 1.36, Apple: 2.9, CPU: 0.91})


@acos.on(CPU)
def _(x: f16 | bf16):
    """The arccosine of a half on a CPU, exact on every code."""
    return _half_exact(x, function=acos)


@acos.on(NV)
def _(x: f16):
    """The arccosine of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=acos)
