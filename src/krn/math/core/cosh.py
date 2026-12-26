from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact


@Versioned
@_libm
@operation
def cosh[F: fp](x: F) -> F:
    """Hyperbolic cosine of x; an infinite argument gives +infinity, and a NaN argument gives NaN."""
    intercepted_by_capture("math.cosh")


cosh.within(f32, precise={NV: 2.37, Apple: 2.1, CPU: 1.88})


@cosh.on(CPU)
def _(x: f16 | bf16):
    """The hyperbolic cosine of a half on a CPU, exact on every code."""
    return _half_exact(x, function=cosh)


@cosh.on(NV)
def _(x: f16):
    """The hyperbolic cosine of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=cosh)
