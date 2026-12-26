from ..._internals.forms import Folded
from ._base import CPU, NV, _libm, bf16, f16, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact


@Folded
@_libm
@operation
def acosh[F: fp](x: F) -> F:
    """Inverse hyperbolic cosine of x for x in [1, inf); an argument below 1 gives NaN, an infinite argument gives
    infinity, and a NaN argument gives NaN."""
    intercepted_by_capture("math.acosh")


@acosh.on(CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic cosine of a half on a CPU, exact on every code."""
    return _half_exact(x, function=acosh)


@acosh.on(NV)
def _(x: f16):
    """The inverse hyperbolic cosine of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=acosh)
