from ... import types as T
from ...fast import math as fast
from ...types.numbers.floating import c64, c128, cfp
from ._base import (
    CPU,
    NV,
    Apple,
    Integer,
    Versioned,
    _libm,
    bf16,
    f16,
    f32,
    fp,
    intercepted_by_capture,
    kernel,
    math,
    operation,
)
from .abs import abs

EDGE = 7.99881172180175781
TINY = 0.0004
TOP = (
    4.89352455891786e-03,
    6.37261928875436e-04,
    1.48572235717979e-05,
    5.12229709037114e-08,
    -8.60467152213735e-11,
    2.00018790482477e-13,
    -2.76076847742355e-16,
)
BOTTOM = (4.89352518554385e-03, 2.26843463243900e-03, 1.18534705686654e-04, 1.19825839466702e-06)


@Versioned
@_libm
@operation
def tanh[F: fp](x: F) -> F:
    """Hyperbolic tangent; an infinite argument gives 1 or -1, and a NaN argument gives NaN.

    Measured: not yet; no sampled ULP bound is recorded for tanh on any target.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (tanh needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.tanh")


tanh.within(f32, approx={NV: 8192, Apple: 5, CPU: 5}, precise={NV: 1.81, Apple: 3, CPU: 2.2})


@tanh.on(method="approx")
def _(x: f32):
    """The approximate tanh of an f32: one quotient of 2 polynomials, with no exponential."""
    size = abs(x)
    held = math.fmin(size, EDGE)
    square = held * held
    value = held * math.poly(square, TOP) / math.poly(square, BOTTOM)
    signed = math.copysign(value, x)
    return signed if size >= TINY else x


@tanh.on(NV, method="approx")
def _(x: f32):
    """The approximate tanh of an f32 on an NVIDIA GPU: its own instruction, `tanh.approx.f32`."""
    return fast.tanh(x)


@kernel
def _of_parts[C: cfp](x: C) -> C:
    """tanh(a + bi) from the functions of its 2 parts, each in the version of the call."""
    real, imag = x.real, x.imag
    if imag.is_(T.zero):
        return x.dtype(tanh(real), imag)
    low, high = math.sinh(real), math.cosh(real)
    sine, cosine = math.sin(imag), math.cos(imag)
    bottom = low * low + cosine * cosine
    if bottom.is_(T.finite):
        return x.dtype(low * high / bottom, sine * cosine / bottom)
    along, across = tanh(real), math.tan(imag)
    if real.is_(T.inf | -T.inf):
        return x.dtype(along, math.copysign(0, imag if across.is_(T.nan) else across))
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


@tanh.on(NV, method="approx")
def _(x: f16 | bf16):
    """The approximate tanh of a half on an NVIDIA GPU: the approximate f32 function, rounded once."""
    return tanh(x.to(f32)).to(x.dtype)
