from ..._internals.forms import Folded
from ._base import CPU, NV, Apple, _libm, bf16, f16, fp, intercepted_by_capture, operation
from ._half_exact import _half_exact
from ._half_once import _half_once


@Folded
@_libm
@operation
def asinh[F: fp](x: F) -> F:
    """Inverse hyperbolic sine of x; an infinite argument gives infinity with its sign, and a NaN argument gives NaN."""
    intercepted_by_capture("math.asinh")


@asinh.on(CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic sine of a half on a CPU, exact on every code."""
    return _half_exact(x, function=asinh)


@asinh.on(Apple)
def _(x: bf16):
    """The inverse hyperbolic sine of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=asinh)


@asinh.on(NV)
def _(x: f16):
    """The inverse hyperbolic sine of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=asinh)
