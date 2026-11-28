from ...types.numbers.floating import c64, c128, cfp
from ...types.numbers.integer import i64
from ...types.numbers.rational import frac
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
    f64,
    fp,
    intercepted_by_capture,
    kernel,
    math,
    operation,
    u64,
)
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
    """Sine; an infinite argument and a NaN argument give NaN."""
    intercepted_by_capture("math.sin")


@sin.on(CPU)
def _(x: f32):
    """The sine of an f32 on an Arm CPU: the kernel that reduces in f64 up to 1e15, and libm past it."""
    if abs(x) <= 1.0e15:
        return _sin_wide(x)
    return _native_row(x)


@sin.on(CPU)
def _(x: f64):
    """The sine of an f64 on an Arm CPU: the branch-free kernel up to a size of 1e6, and libm past it."""
    if abs(x) <= 1.0e6:
        return _sin_f64_lanes(x)
    return _native_row(x)


@sin.on(CPU)
def _(x: bf16):
    """The sine of a `bf16` on an Arm CPU: the lane kernel up to 65504, where its reduction holds, and libm past it."""
    wide = x.to(f32)
    if abs(wide) <= 65504.0:
        return _sin_lanes(wide).to(bf16)
    return sin(wide).to(bf16)


@sin.on(CPU)
def _(x: f16):
    """The sine of an `f16` on a CPU: a branch-free f32 kernel that runs in SIMD lanes, rounded once."""
    return _sin_lanes(x.to(f32)).to(f16)


@sin.on
def _(x: f16 | bf16):
    """The sine of a half through f32, rounded once, where its device has no half function of its own."""
    return sin(x.to(f32)).to(x.dtype)


@kernel
def _from_sinh[C: cfp](x: C) -> C:
    """sin x is -i sinh(ix)."""
    turned = math.sinh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


@sin.on
def _[C: (c64, c128)](x: C):
    """The sine of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _from_sinh(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """The sine of one complex value: sin a cosh b + i cos a sinh b where neither hyperbolic function overflows."""
    real, imag = x.real, x.imag
    if abs(imag) <= 88.0 and real - real == 0.0:
        return x.dtype(sin(real) * math.cosh(imag), math.cos(real) * math.sinh(imag))
    return _from_sinh(x)


@sin.on(scalar=True)
def _[C: (c64, c128)](x: C):
    """The sine of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@sin.on(CPU)
def _(x: c64):
    """The sine of a `c64` on a CPU, computed in f64 from its parts and rounded once: within 0.54 places of a part."""
    real, imag = x.real, x.imag
    if abs(real) <= 1.0e15 and abs(imag) <= 100.0:
        along, across = _sin_cos_wide(real)
        low, high = _sinh_cosh_wide(imag)
        return c64((along * high).to(f32), (across * low).to(f32))
    return _from_sinh(x)


@sin.on(NV)
@sin.on(Apple)
def _(x: c64):
    """The sine of one `c64` on the 2 GPUs measured: the sine and the cosine of the real part from one f32 reduction."""
    real, imag = x.real, x.imag
    if abs(real) <= 262144.0 and abs(imag) <= 88.0:
        along, across = _sin_cos_lanes(real)
        return c64(along * math.cosh(imag), across * math.sinh(imag))
    return _from_sinh(x)


@sin.on(CPU)
def _(x: c128):
    """The sine of one `c128` on a CPU from f64 kernels with no call: one reduction and one exponential."""
    real, imag = x.real, x.imag
    if abs(real) <= 1000.0 and abs(imag) <= 700.0:
        along, across = _sin_cos_f64_quick(real)
        low, high = _sinh_cosh_f64_lanes(imag)
        return c128(along * high, across * low)
    return _from_sinh(x)


@sin.on
def _[I: Integer](x: I):
    """The sine of an integer, rounded to the nearest integer of its type: -1, 0 or 1, with no float."""
    wide = x.to(u64)
    part = _turn(0 - wide if x < 0 else wide)
    up = (part - 1537228672809129301) < 6148914691236517205
    down = ((part + (u64(1) << 63)) - 1537228672809129301) < 6148914691236517205
    size = (i64(1) if up else i64(0)) - (i64(1) if down else i64(0))
    signed = -size if x < 0 else size
    if signed.to(x.dtype).to(i64) != signed:
        raise OverflowError("the sine of x rounds to -1, which the unsigned integer type of x does not hold")
    return signed.to(x.dtype)


@sin.on
def _[Q: frac](x: Q):
    """The sine of a fraction, as a fraction of its type: the float value on a power-of-two denominator."""
    return _dyadic(sin(x.to(x.dtype.fp)), x)
