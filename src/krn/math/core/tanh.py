"""The hyperbolic tangent of every number type, in one file.

    tanh(x, *, method=None)

`method` picks one of 2 versions when the kernel is compiled, and the result has the type of x. A call that
names none takes the fastest, which is all a type with one version needs:

- `"approx"` is the fastest the device has for the type: for an f32, NVIDIA's approximate
  instruction on an NVIDIA GPU, within 2**-11 of the value, and one quotient of 2 polynomials everywhere else,
  within 5 units. A type with no approximate body takes the precise version.
- `"precise"` is the device's own function, within 1 to 3 units of an f32.

    math.tanh(x)                       # the fastest version
    math.tanh(x, method="precise")     # the most exact version

A body is of a version by `@tanh.specialize(method="approx")`, and of the precise one with no method. It names a
device only for what that device alone has or does. A fraction, a half with no function of its own and a float of 8
bits or fewer take the routes the compiler gives every function.
"""

from ... import math
from ... import types as T
from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV, Apple
from ...fast import math as fast
from ...frontend.declarations import intercepted_by_capture
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, c64, c128, cfp, f16, f32, fp
from ...types.numbers.integer import Integer
from .abs import abs

# the approximate f32 version, from Eigen: tanh x = x TOP(x²) / BOTTOM(x²) up to EDGE, where it reaches 1,
# and x itself below TINY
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


# over every normal f32: the quotient on 9 devices, NVIDIA's functions on 4 cards (its instruction as NVIDIA states it)
tanh.within(f32, approx={NV: 8192, Apple: 5, CPU: 5}, precise={NV: 1.81, Apple: 3, CPU: 2.2})


@tanh.specialize(method="approx")
def _(x: f32):
    """The approximate tanh of an f32: one quotient of 2 polynomials, with no exponential.

    It is x TOP(x²) / BOTTOM(x²), Eigen's form, each polynomial a chain of fused multiply-adds. The quotient is 1
    at the edge the operand is held to, and a value below the tiny bound is its own hyperbolic tangent, as a NaN
    is, which no comparison holds."""
    size = abs(x)
    held = math.fmin(size, EDGE)
    square = held * held
    value = held * math.polyval(square, TOP) / math.polyval(square, BOTTOM)
    signed = math.copysign(value, x)
    return signed if size >= TINY else x


@tanh.specialize(target=NV, method="approx")
def _(x: f32):
    """The approximate tanh of an f32 on an NVIDIA GPU: its own instruction, `tanh.approx.f32`."""
    return fast.tanh(x)


@kernel
def _of_parts[C: cfp](x: C) -> C:
    """tanh(a + bi) from the functions of its 2 parts, each in the version of the call.

    A zero b keeps the real function and its own zero. Otherwise the value is one quotient,
    (sinh a cosh a + i sin b cos b) / (sinh(a)**2 + cos(b)**2), whose denominator has no cancellation, wherever
    that denominator is a finite number. It is not for a large a, where the square overflows, and for an infinity
    or a NaN in either part. Those take (tanh a + i tan b) / (1 + i tanh a tan b), with 1 - tanh(a)**2 formed as
    1 / cosh(a)**2: an infinite a gives 1 or -1 and a zero with the sign of sin(2b), whatever b is (C99
    G.6.2.6)."""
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


@tanh.specialize
def _[C: (c64, c128)](x: C):
    """tanh of a complex value, in one version. A `c32` computes in `c64` and rounds once."""
    return _of_parts(x)


@tanh.specialize
def _[I: Integer](x: I):
    """tanh of an integer, rounded to the nearest integer of its type: its sign.

    tanh(1) is 0.76, which rounds to 1, so every integer but 0 gives 1 or -1."""
    return math.sign(x)


@tanh.specialize(target=NV, method="approx")
def _(x: f16 | bf16):
    """The approximate tanh of a half on an NVIDIA GPU: the approximate f32 function, rounded once."""
    return tanh(x.to(f32)).to(x.dtype)
