from ..._internals.forms import Folded
from ._base import CPU, NV, Apple, _libm, bf16, f16, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact
from ._half_once import _half_once


@Folded
@_libm
@operation
def atanh[F: fp](x: F) -> F:
    """Inverse hyperbolic tangent of x for x in (-1, 1); x equal to plus or minus 1 gives plus or minus infinity, an
    argument outside [-1, 1] gives NaN, and a NaN argument gives NaN."""
    intercepted_by_capture("math.atanh")


@atanh.on(CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic tangent of a half on a CPU, exact on every code."""
    return _half_exact(x, function=atanh)


@atanh.on(Apple)
def _(x: bf16):
    """The inverse hyperbolic tangent of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=atanh)


@atanh.on(NV)
def _(x: f16):
    """The inverse hyperbolic tangent of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=atanh)
