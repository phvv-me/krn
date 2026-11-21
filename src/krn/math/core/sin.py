"""The sine of every number type, in one file.

    sin(x, *, method=None)

`method` picks one of 2 versions when the kernel is compiled, and the result has the type of x. A call that names
none takes the fastest, which is all a type with one version needs. No device has an approximate body
yet, so both names give one version: the fast sines of NVIDIA and of Metal bound their absolute error, and near a
zero of the sine that is not within 2**-11 of the value.
"""

from ... import math
from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, c64, c128, cfp, f16, f32, f64, fp
from ...types.numbers.integer import Integer, i64, u64
from ...types.numbers.rational import frac
from ._cos_dd import _cos_dd
from ._dyadic import _dyadic
from ._native_row import _native_row
from ._reduce import _reduce
from ._sin_cos_f64_lanes import _sin_cos_f64_quick
from ._sin_cos_lanes import _sin_cos_lanes
from ._sin_cos_wide import _sin_cos_wide
from ._sin_dd import _sin_dd
from ._sin_f64_lanes import _sin_f64_lanes
from ._sin_lanes import _sin_lanes
from ._sin_wide import _sin_wide
from ._sinh_cosh_f64_lanes import _sinh_cosh_f64_lanes
from ._sinh_cosh_wide import _sinh_cosh_wide
from ._whole import _turn
from .abs import abs
from .where import where


@kernel
def _sin_composed[F: fp](x: F) -> F:
    """sin(x) for |x| > 2**13 (the guard's composed body): the quadrant selects sin or cos of the remainder."""
    size = -x if x < 0 else x
    n, rh, rl = _reduce(size)
    sh, _ = _sin_dd(rh, rl)
    ch, _ = _cos_dd(rh, rl)
    res = sh if n == 0 else ch if n == 1 else -sh if n == 2 else -ch
    return -res if x < 0 else res


@Versioned
@_libm
@operation
def sin[F: fp](x: F) -> F:
    """Sine; an infinite argument and a NaN argument give NaN.

    Measured on the CPU host (neon), exhaustive over the zero and normal f32 inputs with a normal result: 0.84581 ULP
    worst, at x = 1.5256375801806806e21 (bits 0x62a568f3). The CPU row is the host's libm sinf, so this figure is that
    libm's, as the device behavior the CPU runs.
    Measured on apple_m4: below 2**13 krn's f32 kernel on an M4 (1.49 ULP worst at every f32 value from 2**-2 up),
    and the precise row on the chips before it, whose results there stay at or under 3 ULP (none above 3 ULP lies
    below 16188.6; its worst over all |x| is 3.447 ULP, at x = 1.7807753674227712e16, bits 0x5a7d103b). From 2**13 up
    to the largest finite f32, over both signs, the composed body: 0.980 ULP worst, at x = 1.0379352470771026e21
    (bits 0x626110fb).
    On apple_m4 a float32 call emits the subnormal-flush PrecisionWarning, as atan and sinpi do: the composed body's own
    arithmetic is the reason, and its inputs above 2**13 are never subnormal.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (sin needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.sin")


@sin.specialize(target=CPU)
def _(x: f32):
    """The sine of an f32 on an Arm CPU: the kernel that reduces in f64 up to 1e15, and libm past it.

    Within 0.53 places, where libm is within 0.85. Over 4.2 million values in [-8, 8] it takes 0.28 ns a value on
    an M4 Pro, where libm takes 0.70. On a host of 32 cores with AVX2 the branch keeps the loop out of lanes and
    the same body takes 0.70 ns against 0.54, so those CPUs keep libm."""
    if abs(x) <= 1.0e15:
        return _sin_wide(x)
    return _native_row(x)


@sin.specialize(target=CPU)
def _(x: f64):
    """The sine of an f64 on an Arm CPU: the branch-free kernel up to a size of 1e6, and libm past it.

    Within 0.89 places there, where libm is within 0.80. Over 2.1 million values in [-8, 8] it takes 0.50 ns a
    value on an M4 Pro, where libm takes 0.82. The kernel without what its reduction loses took 0.38 and was
    within 1.35 places."""
    if abs(x) <= 1.0e6:
        return _sin_f64_lanes(x)
    return _native_row(x)


@sin.specialize(target=CPU)
def _(x: bf16):
    """The sine of a `bf16` on an Arm CPU: the lane kernel up to 65504, where its reduction holds, and libm past it.

    The same code as libm's f32 function rounded once at every code. Over 4.2 million values in [-8, 8] it takes
    0.29 ns a value on an M4 Pro, where libm takes 0.73. On a host of 32 cores with AVX2 the same body takes 1.20 ns
    against 0.89, since the branch keeps the loop out of lanes there, so those CPUs keep libm."""
    wide = x.to(f32)
    if abs(wide) <= 65504.0:
        return _sin_lanes(wide).to(bf16)
    return sin(wide).to(bf16)


@sin.specialize(target=CPU)
def _(x: f16):
    """The sine of an `f16` on a CPU: a branch-free f32 kernel that runs in SIMD lanes, rounded once.

    The correctly rounded value at all but 4 of the 61,442 codes that are no subnormal, as the f32 function of libm
    rounded once. Over 4.2 million values it takes 0.60 ms on an M4 Pro and 1.61 ms on a host of 32 cores with AVX2,
    where libm takes 3.14 and 3.43 ms. A `bf16` holds sizes the kernel's reduction does not, and keeps libm."""
    return _sin_lanes(x.to(f32)).to(f16)


@sin.specialize
def _(x: f16 | bf16):
    """The sine of a half through f32, rounded once, where its device has no half function of its own.

    Within one place of the exact value on the devices measured. It is the route the CUDA headers take for their
    half functions, and the fastest one measured: a form on the integers of the bits takes 4 to 20 times as long."""
    return sin(x.to(f32)).to(x.dtype)


@kernel
def _from_sinh[C: cfp](x: C) -> C:
    """sin x is -i sinh(ix)."""
    turned = math.sinh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


@sin.specialize
def _[C: (c64, c128)](x: C):
    """The sine of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _from_sinh(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """The sine of one complex value: sin a cosh b + i cos a sinh b where neither hyperbolic function overflows.

    The 2 products are the answer for a finite a and a b within 88 of zero, in either width. Past that, and for an
    infinite or NaN a, the hyperbolic sine of the operand turned a quarter applies its growth in steps and holds the
    special values."""
    real, imag = x.real, x.imag
    if abs(imag) <= 88.0 and real - real == 0.0:
        return x.dtype(sin(real) * math.cosh(imag), math.cos(real) * math.sinh(imag))
    return _from_sinh(x)


@sin.specialize(scalar=True)
def _[C: (c64, c128)](x: C):
    """The sine of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@sin.specialize(target=CPU)
def _(x: c64):
    """The sine of a `c64` on a CPU, computed in f64 from its parts and rounded once: within 0.54 places of a part.

    sin(a + bi) is sin a cosh b + i cos a sinh b: the sine and the cosine of a come from one reduction in f64 and
    the 2 hyperbolic functions of b from one f64 exponential, with no call. Over 4.2 million values it takes 0.66 ns
    a value on an M4 Pro and 1.01 on a host of 32 cores with AVX2, where the row on the f32 functions takes 2.27
    and 2.40 and is within 1.94 and 2.76 places. A real part past 1e15, an imaginary part past 100 either way, and
    an infinity or a NaN in either part keep that row, which holds the special values."""
    real, imag = x.real, x.imag
    if abs(real) <= 1.0e15 and abs(imag) <= 100.0:
        along, across = _sin_cos_wide(real)
        low, high = _sinh_cosh_wide(imag)
        return c64((along * high).to(f32), (across * low).to(f32))
    return _from_sinh(x)


@sin.specialize(target=NV)
@sin.specialize(target=Apple)
def _(x: c64):
    """The sine of one `c64` on the 2 GPUs measured: the sine and the cosine of the real part from one f32 reduction.

    Over 16,384 values, in places and ns a value with 8 evaluations a value: on an Apple M4 GPU 3.16 and 0.400
    against 3.70 and 0.587 for the row on the device's sine and cosine; on an RTX 4090 3.16 and 0.0187 against 3.24
    and 0.0253. A real part past 2**18, an imaginary part past 88 either way, and an infinity or a NaN keep the
    general row."""
    real, imag = x.real, x.imag
    if abs(real) <= 262144.0 and abs(imag) <= 88.0:
        along, across = _sin_cos_lanes(real)
        return c64(along * math.cosh(imag), across * math.sinh(imag))
    return _from_sinh(x)


@sin.specialize(target=CPU)
def _(x: c128):
    """The sine of one `c128` on a CPU from f64 kernels with no call: one reduction and one exponential.

    Over 16,384 values, in places and ns a value: on an M4 Pro 2.50 and 1.00 against 2.08 and 1.73 for the row on
    libm; on a host of 32 cores with AVX2 2.50 and 1.50 against 2.57 and 2.59. A real part past 1000, an imaginary
    part past 700 either way, and an infinity or a NaN keep the general row."""
    real, imag = x.real, x.imag
    if abs(real) <= 1000.0 and abs(imag) <= 700.0:
        along, across = _sin_cos_f64_quick(real)
        low, high = _sinh_cosh_f64_lanes(imag)
        return c128(along * high, across * low)
    return _from_sinh(x)


@sin.specialize
def _[I: Integer](x: I):
    """The sine of an integer, rounded to the nearest integer of its type: -1, 0 or 1, with no float.

    The sine is at least 1/2 from a twelfth of a turn to 5 twelfths and at most -1/2 from 7 twelfths to 11, so the
    answer is read from the fraction of a turn that |x| radians is (`_turn`: integer products with 192 bits of
    1 / (2 pi)), and the sign of x turns it. A -1 in an unsigned type raises OverflowError. The fraction is right to
    6 units of its 64th bit: no integer of 32 bits or fewer is that close to a boundary, and about 50 of the 2**64
    of a 64-bit type may be, which are not listed."""
    wide = x.to(u64)
    part = _turn(where(x < 0, 0 - wide, wide))
    up = (part - 1537228672809129301) < 6148914691236517205
    down = ((part + (u64(1) << 63)) - 1537228672809129301) < 6148914691236517205
    size = where(up, i64(1), i64(0)) - where(down, i64(1), i64(0))
    signed = where(x < 0, -size, size)
    if signed.to(x.dtype).to(i64) != signed:
        raise OverflowError("the sine of x rounds to -1, which the unsigned integer type of x does not hold")
    return signed.to(x.dtype)


@sin.specialize
def _[Q: frac](x: Q):
    """The sine of a fraction, as a fraction of its type: the float value on a power-of-two denominator.

    The function is computed in the float that holds the parts of the fraction, f32 for parts of 16 bits or fewer
    and f64 for wider ones (f32 for a `q64` on a device with no f64), and its value is placed by `_dyadic`."""
    return _dyadic(sin(x.to(x.dtype.fp)), x)
