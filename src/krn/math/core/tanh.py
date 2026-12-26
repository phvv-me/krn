from ... import types as T
from ...facts.targets import Intel
from ...types.numbers.floating import c64, c128, cfp
from ._base import (
    AMD,
    CPU,
    F32,
    NV,
    Apple,
    Integer,
    Versioned,
    _libm,
    f32,
    fp,
    intercepted_by_capture,
    kernel,
    math,
    native,
    operation,
)
from .abs import abs
from .exp2 import exp2
from .recip import recip


@Versioned
@_libm
@native(NV, method="approx", nvvm={F32: "nv.fast_tanh"})
@operation
def tanh[F: fp](x: F) -> F:
    """Hyperbolic tangent; an infinite argument gives 1 or -1, and a NaN argument gives NaN.

    `tanh.bound` gives the largest error of each version on each vendor's devices."""
    intercepted_by_capture("math.tanh")


tanh.within(
    f32,
    approx={NV: 8192, Apple: 40, AMD: 40},
    precise={NV: 1.81, Apple: 3, CPU: 2.2, AMD: 1.41, Intel: 5},
)


@tanh.on(Apple | AMD, method="approx")
def _(x: f32):
    """The approximate tanh from one exponential, and x - x**3 / 3 near zero, where that form loses its digits."""
    near = x * math.fma(x * x, -0.3333333333333333, 1.0)
    far = math.fma(recip(exp2(x * 2.8853900817779268) + 1.0), -2.0, 1.0)
    return near if abs(x) < 0.0625 else far


@kernel
def _of_parts[C: cfp](x: C) -> C:
    """tanh(a + bi) from the functions of its 2 parts, each in the version of the call."""
    real, imag = x.real, x.imag
    if math.is_(imag, T.zero):
        return x.dtype(tanh(real), imag)
    low, high = math.sinh(real), math.cosh(real)
    sine, cosine = math.sin(imag), math.cos(imag)
    bottom = low * low + cosine * cosine
    if math.is_(bottom, T.finite):
        return x.dtype(low * high / bottom, sine * cosine / bottom)
    along, across = tanh(real), math.tan(imag)
    if math.is_(real, T.inf | -T.inf):
        return x.dtype(along, math.copysign(0, imag if math.is_(across, T.nan) else across))
    scale = 1 + (along * across) * (along * across)
    return x.dtype(along * (1 + across * across) / scale, across / scale / (high * high))


@tanh.on
def _[C: (c64, c128)](x: C):
    """tanh of a complex value, in one version. A `c32` computes in `c64` and rounds once."""
    return _of_parts(x)


@tanh.on
def _[I: Integer](x: I):
    """tanh of an integer, rounded to the nearest integer of its type: its sign."""
    return math.sign(x)
