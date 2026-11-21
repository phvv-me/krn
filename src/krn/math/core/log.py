"""The natural logarithm of every number type, in one file.

    log(x, *, method=None)

`method` picks one of 2 versions when the kernel is compiled, and the result has the type of x. A call that names
none takes the fastest, which is all a type with one version needs. `"approx"` is NVIDIA's fast instruction
for an f32, and `"precise"` the function of the device, or krn's own kernel where that is faster, as on a CPU. A
type or a device with no approximate body takes the precise version: Metal has one logarithm.
"""

from ... import math
from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV
from ...fast import math as fast
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, c64, c128, cfp, f16, f32, f64, fp
from ...types.numbers.integer import Integer
from ...types.numbers.rational import frac
from ._angle_f64_lanes import _angle_f64_lanes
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


@log.specialize(target=NV, method="approx")
def _(x: f32):
    """The approximate natural logarithm of an f32 on an NVIDIA GPU: `lg2.approx.f32` times ln 2."""
    return fast.log(x)


@log.specialize
def _(x: f16 | bf16):
    """The natural logarithm of a half through f32, rounded once, where its device has no half function of its own.

    Within one place of the exact value on the devices measured. It is the route the CUDA headers take for their
    half functions, and the fastest one measured: a form on the integers of the bits takes 4 to 20 times as long."""
    return log(x.to(f32)).to(x.dtype)


@log.specialize(target=CPU)
def _(x: f32):
    """The natural logarithm of an f32 on a CPU: the branch-free kernel, which runs in SIMD lanes.

    Within 0.77 places, where libm is within 0.53 to 0.78. Over 4.2 million values it takes 0.17 ns a value on an
    M4 Pro and 0.39 on a host of 32 cores with AVX2, where libm takes 0.25 and 0.44."""
    return _log_lanes(x)


@log.specialize(target=CPU)
def _(x: f16 | bf16):
    """The natural logarithm of a half on a CPU: a branch-free f32 kernel that runs in SIMD lanes, rounded once."""
    return _log_lanes(x.to(f32)).to(x.dtype)


@kernel
def _from_parts[C: cfp](x: C) -> C:
    """The principal logarithm: ln|x| and the angle of x in (-pi, pi], cut along the negative real axis.

    Near the unit circle ln|x| is half of log1p(|x|**2 - 1), formed from the larger part without cancellation in it.
    Above 2**100 the parts are scaled by 2**-48 before their length is taken, and 48 ln 2 is added back, so the length
    of 2 parts near the largest float does not overflow. Below 2**-100 they are scaled by 2**48, so the length of 2
    parts below the smallest normal float is not rounded to their coarse spacing."""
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


@log.specialize
def _[C: (c64, c128)](x: C):
    """The logarithm of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _from_parts(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """The logarithm of one complex value: half the logarithm of the sum of its squares, from 1e-13 to 1e18.

    Between those bounds the sum of the squares neither overflows nor loses a part below the normal floats in either
    width, so no length function is called and only the form that is the answer is computed: the one beside the unit
    circle, or the logarithm of the sum. Past them the general row chooses between its scaled forms. For a `c64` on an
    Apple M4 GPU this takes 0.107 ns a value where the general row takes 0.320, and is within 1.13 places where that
    row is within 1.66."""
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


@log.specialize(scalar=True)
def _[C: (c64, c128)](x: C):
    """The logarithm of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@log.specialize(target=CPU)
def _(x: c64):
    """The logarithm of a `c64` on a CPU, its real part computed in f64 and rounded once.

    ln|x| is half the f64 logarithm of real**2 + imag**2: in f64 the sum neither overflows nor loses the digits of
    a length beside 1, so the 3 scaled forms the general row computes and chooses between are not needed. The real
    part is within 0.50 places and the angle is the f32 `atan2` of the host (0.69 places on an M4 Pro, 1.05 with
    glibc). Over 4.2 million values it takes 1.22 ns a value on an M4 Pro and 1.46 on a host of 32 cores with AVX2,
    where the general row takes 3.24 and 2.97 and is within 2.50 and 2.05 places. An infinity or a NaN in either
    part keeps that row."""
    real, imag = x.real, x.imag
    if math.isfinite(real) and math.isfinite(imag) and (real != 0.0 or imag != 0.0):
        a, b = real.to(f64), imag.to(f64)
        return c64((0.5 * log(a * a + b * b)).to(f32), _angle_f64_lanes(b, a).to(f32))
    return _from_parts(x)


@log.specialize(target=CPU)
def _(x: c128):
    """The logarithm of one `c128` on a CPU: the row for one value with its angle from the f64 kernel.

    The angle was most of the time: libm's `atan2` takes 2.42 ns a value on an M4 Pro and the kernel 0.34, within
    1.24 places where libm is within 0.71."""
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


@log.specialize
def _[I: Integer](x: I):
    """The logarithm of an integer, rounded to the nearest integer of its type: a count of constants, with no float.

    ln x rounds to k from the integer just above e**(k - 1/2) on, so the result is how many of those steps x has
    reached: 5 comparisons for an `i8`, 21 for an `i32`, 44 for a `u64`. Zero raises OverflowError, since its
    logarithm is minus infinity and an integer has none, and an x below zero raises ValueError."""
    if x == 0:
        raise OverflowError("the logarithm of 0 is minus infinity, which the integer type of x does not hold")
    if x < 0:
        raise ValueError("the logarithm of an integer below zero is no number")
    return _log_whole(x)


@log.specialize
def _[Q: frac](x: Q):
    """The logarithm of a fraction, as a fraction of its type: the float value on a power-of-two denominator.

    The function is computed in the float that holds the parts of the fraction, f32 for parts of 16 bits or fewer
    and f64 for wider ones (f32 for a `q64` on a device with no f64), and its value is placed by `_dyadic`."""
    return _dyadic(log(x.to(x.dtype.fp)), x)
