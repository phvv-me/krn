"""The exponential of every number type, in one file.

    exp(x, *, method=None)

`method` picks one of 2 versions when the kernel is compiled, and the result has the type of x. A call that names
none takes the fastest, which is all a type with one version needs. `"approx"` is the vendor's fast function
for an f32 on a GPU, and `"precise"` the function of the device, or krn's own kernel where that is faster, as on a
CPU. A type or a device with no approximate body takes the precise version.
"""

from ... import math
from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV, Apple
from ...fast import math as fast
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, c64, c128, cfp, f16, f32, f64, fp
from ...types.numbers.integer import Integer
from ...types.numbers.rational import frac
from ..complex_rows import _scaled
from ._dyadic import _dyadic
from ._exp_double import _exp_double
from ._exp_f64_lanes import _exp_f64_lanes
from ._exp_lanes import _exp_lanes
from ._exp_wide import _exp_wide
from ._sin_cos_f64_lanes import _sin_cos_f64_quick
from ._sin_cos_lanes import _sin_cos_lanes
from ._sin_cos_wide import _sin_cos_wide
from ._whole import _exp_most, _exp_whole
from .exp2 import exp2


@Versioned
@_libm
@operation
def exp[F: fp](x: F) -> F:
    """IEEE exponential; overflow returns infinity, never an exception.

    Measured on the CPU host (neon), sampled: 0.514 ULP worst over 8,773,664 finite results of the f32 patterns.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (exp needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return exp2(x * 1.4426950408889634)


@exp.specialize(target=NV, method="approx")
@exp.specialize(target=Apple, method="approx")
def _(x: f32):
    """The approximate e**x of an f32 on a GPU: the vendor's own fast function.

    NVIDIA's is its instruction `ex2.approx.f32` of x log2 e, and Apple's is Metal's fast exp."""
    return fast.exp(x)


@exp.specialize(target=CPU)
def _(x: f32):
    """e**x of an f32 on a CPU: a branch-free kernel in f64 lanes, rounded once, where libm is a call a value.

    Within 0.503 places, inside the 0.514 krn states for it. Over 4.2 million values it takes 0.17 ns a value on
    an M4 Pro and 0.41 on a host of 32 cores with AVX2, where libm takes 0.20 and 0.51."""
    return _exp_wide(x)


@exp.specialize(target=CPU)
def _(x: f64):
    """e**x of an f64 on an Arm CPU: the branch-free kernel, which runs in SIMD lanes.

    Within 0.89 places, where libm is within 0.50, and twice as fast: 0.33 ns a value against 0.66 over 2.1 million
    values on an M4 Pro. On a host of 32 cores with AVX2 the same kernel is slower than glibc (0.97 ns against
    0.83), so those CPUs keep libm."""
    return _exp_f64_lanes(x)


@exp.specialize(target=CPU)
def _(x: f16 | bf16):
    """e**x of a half on a CPU: a branch-free f32 kernel that runs in SIMD lanes, rounded once.

    Within one place of the exact value. Over 4.2 million halves it takes 0.63 ms on an M4 Pro and 1.65 ms on a
    host of 32 cores with AVX2, where the f32 function of libm takes 0.78 and 2.79 ms."""
    return _exp_lanes(x.to(f32)).to(x.dtype)


@kernel
def _turned[C: cfp](x: C) -> C:
    """e**real turned by imag radians.

    A real x keeps its zero imaginary part and its sign. e**-inf is zero in any direction, and e**+inf in no direction
    is an infinity with a NaN imaginary part."""
    real, imag = x.real, x.imag
    size = exp(real)
    turned_real, turned_imag = _scaled(size, exp(real * 0.25), math.cos(imag), math.sin(imag))
    undirected = not math.isfinite(imag)  # an infinite or NaN angle
    edge = x.dtype(0.0, 0.0) if real < 0.0 else x.dtype(size, math.nan)
    turned = x.dtype(turned_real, turned_imag)
    return x.dtype(size, imag) if imag == 0.0 else edge if undirected and math.isinf(real) else turned


@exp.specialize
def _[C: (c64, c128)](x: C):
    """e**x of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _turned(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """e**x of one complex value: the 2 products alone where e**real is a normal float, and the scaled form past it.

    A real part within 87 of zero gives a normal e**real in either width, so with a finite angle nothing overflows
    and the form that scales in steps is not computed."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 87.0 and imag - imag == 0.0:
        grown = exp(real)
        return x.dtype(grown * math.cos(imag), grown * math.sin(imag))
    return _turned(x)


@exp.specialize(scalar=True)
def _[C: (c64, c128)](x: C):
    """e**x of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@exp.specialize(target=CPU)
def _(x: c64):
    """e**x of a `c64` on a CPU, computed in f64 from its parts and rounded once: within 0.54 places of a part.

    e**real is the f64 kernel, and the sine and the cosine of imag come from one reduction in f64, with no call.
    Over 4.2 million values it takes 0.53 ns a value on an M4 Pro and 0.88 on a host of 32 cores with AVX2, where
    the row on the f32 functions takes 1.59 and 1.42 and is within 1.89 places. A real part past 100 either way, an
    angle past 1e15, and an infinity or a NaN in either part keep that row, which holds the special values."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 100.0 and math.abs(imag) <= 1.0e15:
        sine, cosine = _sin_cos_wide(imag)
        size = _exp_double(real.to(f64))
        return c64((size * cosine).to(f32), (size * sine).to(f32))
    return _turned(x)


@exp.specialize
def _(x: f16 | bf16):
    """e**x of a half through f32, rounded once, where its device has no half function of its own.

    Within one place of the exact value on the devices measured. It is the route the CUDA headers take for their
    half functions, and the fastest one measured: a form on the integers of the bits takes 4 to 20 times as long."""
    return exp(x.to(f32)).to(x.dtype)


@exp.specialize(target=NV)
@exp.specialize(target=Apple)
def _(x: c64):
    """e**x of one `c64` on the 2 GPUs measured: the sine and the cosine of the angle from one f32 reduction.

    Over 16,384 values, in places and ns a value with 8 evaluations a value: on an Apple M4 GPU 2.13 and 0.266
    against 2.89 and 0.370 for the row on the device's sine and cosine; on an RTX 4090 the same 3.03 places and
    0.0187 against 0.0215. A real part past 87 either way, an angle past 2**18, and an infinity or a NaN keep the
    general row."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 87.0 and math.abs(imag) <= 262144.0:
        sine, cosine = _sin_cos_lanes(imag)
        grown = exp(real)
        return c64(grown * cosine, grown * sine)
    return _turned(x)


@exp.specialize(target=CPU)
def _(x: c128):
    """e**x of one `c128` on a CPU from f64 kernels with no call: one exponential and one reduction.

    Over 16,384 values, in places and ns a value: on an M4 Pro 2.10 and 0.85 against 2.10 and 1.29 for the row on
    libm; on a host of 32 cores with AVX2 2.06 and 1.42 against 1.80 and 1.88. A real part past 700 either way, an
    angle past 1000, and an infinity or a NaN keep the general row."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 700.0 and math.abs(imag) <= 1000.0:
        sine, cosine = _sin_cos_f64_quick(imag)
        grown = _exp_f64_lanes(real)
        return c128(grown * cosine, grown * sine)
    return _turned(x)


@exp.specialize
def _[I: Integer](x: I):
    """e**x of an integer, rounded to the nearest integer of its type: a constant chosen by x, with no float.

    An x below zero gives 0 (e**-1 is 0.37) and 0 gives 1. Past the last x whose power its type holds (4 for an
    `i8`, 21 for an `i32`, 43 for an `i64`) the call raises OverflowError, as an integer has no infinity."""
    if x > _exp_most(x):
        raise OverflowError("e**x is past the largest value of the integer type of x")
    return _exp_whole(x)


@exp.specialize
def _[Q: frac](x: Q):
    """e**x of a fraction, as a fraction of its type: the float value on a power-of-two denominator.

    The function is computed in the float that holds the parts of the fraction, f32 for parts of 16 bits or fewer
    and f64 for wider ones (f32 for a `q64` on a device with no f64), and its value is placed by `_dyadic`."""
    return _dyadic(exp(x.to(x.dtype.fp)), x)


@exp.specialize(target=NV, method="approx")
def _(x: f16 | bf16):
    """The approximate e**x of a half on an NVIDIA GPU: the approximate f32 function, rounded once."""
    return exp(x.to(f32)).to(x.dtype)
