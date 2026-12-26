from ..._internals.forms import Periodic
from ._base import (
    CPU,
    F32,
    NV,
    Apple,
    _libm,
    bf16,
    f16,
    f32,
    fp,
    intercepted_by_capture,
    native,
    operation,
)
from ._half_exact import _half_exact
from ._half_once import _half_once


@Periodic
@_libm
@native(NV, Apple, method="approx", nvvm={F32: "nv.fast_tan"}, air={F32: "apple.fast_tan"})
@operation
def tan[F: fp](x: F) -> F:
    """Tangent of x in radians, correctly rounded where libm is. An infinity or a NaN gives NaN.

    Its `approx` version is the approximate sine over the approximate cosine, for angles up to 100 pi.
    """
    intercepted_by_capture("math.tan")


tan.within(f32, precise={NV: 3.1, Apple: 5, CPU: 1.49})


@tan.on(CPU)
def _(x: f16 | bf16):
    """The tangent of a half on a CPU, exact on every code."""
    return _half_exact(x, function=tan)


@tan.on(Apple)
def _(x: bf16):
    """The tangent of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=tan)


@tan.on(Apple)
def _(x: f16):
    """The tangent of an f16 on an Apple GPU: the f32 function, rounded once."""
    return tan(x.to(f32)).to(x.dtype)


@tan.on(NV)
def _(x: f16):
    """The tangent of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=tan)
