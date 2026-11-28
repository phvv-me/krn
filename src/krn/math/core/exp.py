from ...fast import math as fast
from ...types.numbers.floating import c64, c128, cfp
from ...types.numbers.rational import frac
from ..complex_rows import _scaled
from ._base import CPU, NV, Apple, Integer, Versioned, _libm, bf16, f16, f32, f64, fp, kernel, math, operation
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


@exp.on(NV, method="approx")
@exp.on(Apple, method="approx")
def _(x: f32):
    """The approximate e**x of an f32 on a GPU: the vendor's own fast function."""
    return fast.exp(x)


@exp.on(CPU)
def _(x: f32):
    """e**x of an f32 on a CPU: a branch-free kernel in f64 lanes, rounded once, where libm is a call a value."""
    return _exp_wide(x)


@exp.on(CPU)
def _(x: f64):
    """e**x of an f64 on an Arm CPU: the branch-free kernel, which runs in SIMD lanes."""
    return _exp_f64_lanes(x)


@exp.on(CPU)
def _(x: f16 | bf16):
    """e**x of a half on a CPU: a branch-free f32 kernel that runs in SIMD lanes, rounded once."""
    return _exp_lanes(x.to(f32)).to(x.dtype)


@kernel
def _turned[C: cfp](x: C) -> C:
    """e**real turned by imag radians."""
    real, imag = x.real, x.imag
    size = exp(real)
    turned_real, turned_imag = _scaled(size, exp(real * 0.25), math.cos(imag), math.sin(imag))
    undirected = not math.isfinite(imag)
    edge = x.dtype(0.0, 0.0) if real < 0.0 else x.dtype(size, math.nan)
    turned = x.dtype(turned_real, turned_imag)
    return x.dtype(size, imag) if imag == 0.0 else edge if undirected and math.isinf(real) else turned


@exp.on
def _[C: (c64, c128)](x: C):
    """e**x of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _turned(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """e**x of one complex value: the 2 products alone where e**real is a normal float, and the scaled form past it."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 87.0 and imag - imag == 0.0:
        grown = exp(real)
        return x.dtype(grown * math.cos(imag), grown * math.sin(imag))
    return _turned(x)


@exp.on(scalar=True)
def _[C: (c64, c128)](x: C):
    """e**x of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@exp.on(CPU)
def _(x: c64):
    """e**x of a `c64` on a CPU, computed in f64 from its parts and rounded once: within 0.54 places of a part."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 100.0 and math.abs(imag) <= 1.0e15:
        sine, cosine = _sin_cos_wide(imag)
        size = _exp_double(real.to(f64))
        return c64((size * cosine).to(f32), (size * sine).to(f32))
    return _turned(x)


@exp.on
def _(x: f16 | bf16):
    """e**x of a half through f32, rounded once, where its device has no half function of its own."""
    return exp(x.to(f32)).to(x.dtype)


@exp.on(NV)
@exp.on(Apple)
def _(x: c64):
    """e**x of one `c64` on the 2 GPUs measured: the sine and the cosine of the angle from one f32 reduction."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 87.0 and math.abs(imag) <= 262144.0:
        sine, cosine = _sin_cos_lanes(imag)
        grown = exp(real)
        return c64(grown * cosine, grown * sine)
    return _turned(x)


@exp.on(CPU)
def _(x: c128):
    """e**x of one `c128` on a CPU from f64 kernels with no call: one exponential and one reduction."""
    real, imag = x.real, x.imag
    if math.abs(real) <= 700.0 and math.abs(imag) <= 1000.0:
        sine, cosine = _sin_cos_f64_quick(imag)
        grown = _exp_f64_lanes(real)
        return c128(grown * cosine, grown * sine)
    return _turned(x)


@exp.on
def _[I: Integer](x: I):
    """e**x of an integer, rounded to the nearest integer of its type: a constant chosen by x, with no float."""
    if x > _exp_most(x):
        raise OverflowError("e**x is past the largest value of the integer type of x")
    return _exp_whole(x)


@exp.on
def _[Q: frac](x: Q):
    """e**x of a fraction, as a fraction of its type: the float value on a power-of-two denominator."""
    return _dyadic(exp(x.to(x.dtype.fp)), x)


@exp.on(NV, method="approx")
def _(x: f16 | bf16):
    """The approximate e**x of a half on an NVIDIA GPU: the approximate f32 function, rounded once."""
    return exp(x.to(f32)).to(x.dtype)
