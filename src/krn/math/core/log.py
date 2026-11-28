from ...fast import math as fast
from ...types.numbers.floating import c64, c128, cfp
from ...types.numbers.rational import frac
from ._angle_f64_lanes import _angle_f64_lanes
from ._base import CPU, NV, Integer, Versioned, _libm, bf16, f16, f32, f64, fp, kernel, math, operation
from ._dyadic import _dyadic
from ._log_lanes import _log_lanes
from ._whole import _log_whole
from .log2 import log2


@Versioned
@_libm
@operation
def log[F: fp](x: F) -> F:
    """Natural logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives infinity.

    Measured on the CPU host (neon), sampled: 0.554 ULP worst over 8,323,071 finite results of the f32 patterns; the
    x86 host of the card (avx2, glibc's logf), by the same sweep: 0.808 ULP.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (log needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return log2(x) * 0.6931471805599453


@log.on(NV, method="approx")
def _(x: f32):
    """The approximate natural logarithm of an f32 on an NVIDIA GPU: `lg2.approx.f32` times ln 2."""
    return fast.log(x)


@log.on
def _(x: f16 | bf16):
    """The natural logarithm of a half through f32, rounded once, where its device has no half function of its own."""
    return log(x.to(f32)).to(x.dtype)


@log.on(CPU)
def _(x: f32):
    """The natural logarithm of an f32 on a CPU: the branch-free kernel, which runs in SIMD lanes."""
    return _log_lanes(x)


@log.on(CPU)
def _(x: f16 | bf16):
    """The natural logarithm of a half on a CPU: a branch-free f32 kernel that runs in SIMD lanes, rounded once."""
    return _log_lanes(x.to(f32)).to(x.dtype)


@kernel
def _from_parts[C: cfp](x: C) -> C:
    """The principal logarithm: ln|x| and the angle of x in (-pi, pi], cut along the negative real axis."""
    real, imag = x.real, x.imag
    size = math.hypot(real, imag)
    larger = math.max(math.abs(real), math.abs(imag))
    smaller = math.min(math.abs(real), math.abs(imag))
    near_one = 0.5 * math.log1p((larger - 1.0) * (larger + 1.0) + smaller * smaller)
    scaled = math.log(math.hypot(real * 3.552713678800501e-15, imag * 3.552713678800501e-15)) + 33.27106466687737
    lifted = math.log(math.hypot(real * 281474976710656.0, imag * 281474976710656.0)) - 33.27106466687737
    lone = lifted if larger < 7.888609052210118e-31 else math.log(size)
    far = scaled if larger > 1.2676506002282294e30 and size - size != 0.0 else lone
    return x.dtype(near_one if size > 0.5 and size < 2.0 else far, math.atan2(imag, real))


@log.on
def _[C: (c64, c128)](x: C):
    """The logarithm of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _from_parts(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """The logarithm of one complex value: half the logarithm of the sum of its squares, from 1e-13 to 1e18."""
    real, imag = x.real, x.imag
    larger = math.max(math.abs(real), math.abs(imag))
    if larger >= 1.0e-13 and larger <= 1.0e18:
        total = real * real + imag * imag
        if total > 0.25 and total < 4.0:
            smaller = math.min(math.abs(real), math.abs(imag))
            near_one = 0.5 * math.log1p((larger - 1.0) * (larger + 1.0) + smaller * smaller)
            return x.dtype(near_one, math.atan2(imag, real))
        return x.dtype(0.5 * log(total), math.atan2(imag, real))
    return _from_parts(x)


@log.on(scalar=True)
def _[C: (c64, c128)](x: C):
    """The logarithm of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@log.on(CPU)
def _(x: c64):
    """The logarithm of a `c64` on a CPU, its real part computed in f64 and rounded once."""
    real, imag = x.real, x.imag
    if math.isfinite(real) and math.isfinite(imag) and (real != 0.0 or imag != 0.0):
        a, b = real.to(f64), imag.to(f64)
        return c64((0.5 * log(a * a + b * b)).to(f32), _angle_f64_lanes(b, a).to(f32))
    return _from_parts(x)


@log.on(CPU)
def _(x: c128):
    """The logarithm of one `c128` on a CPU: the row for one value with its angle from the f64 kernel."""
    real, imag = x.real, x.imag
    larger = math.max(math.abs(real), math.abs(imag))
    if larger >= 1.0e-13 and larger <= 1.0e18:
        total = real * real + imag * imag
        angle = _angle_f64_lanes(imag, real)
        if total > 0.25 and total < 4.0:
            smaller = math.min(math.abs(real), math.abs(imag))
            return c128(0.5 * math.log1p((larger - 1.0) * (larger + 1.0) + smaller * smaller), angle)
        return c128(0.5 * log(total), angle)
    return _from_parts(x)


@log.on
def _[I: Integer](x: I):
    """The logarithm of an integer, rounded to the nearest integer of its type: a count of constants, with no float."""
    if x == 0:
        raise OverflowError("the logarithm of 0 is minus infinity, which the integer type of x does not hold")
    if x < 0:
        raise ValueError("the logarithm of an integer below zero is no number")
    return _log_whole(x)


@log.on
def _[Q: frac](x: Q):
    """The logarithm of a fraction, as a fraction of its type: the float value on a power-of-two denominator."""
    return _dyadic(log(x.to(x.dtype.fp)), x)
