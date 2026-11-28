from ..._internals.forms import Rounded
from ..._internals.operation import FLOAT32_64, add_row
from ...compiler.dtypes import BF16, F32, F128
from ...compiler.ir import Fn, Math
from ...facts.targets import AMD, Feature, Intel
from ...types.numbers.floating import c64, c128, cfp
from ...types.numbers.integer import i64
from ...types.numbers.rational import frac
from ._base import (
    CPU,
    F16,
    NV,
    Apple,
    Expr,
    Integer,
    Services,
    Span,
    bf16,
    compose,
    f16,
    f32,
    fp,
    intercepted_by_capture,
    kernel,
    math,
    native,
    operation,
    u64,
)
from ._dyadic import _dyadic
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .sqrt_composed import sqrt_composed


def _sqrt(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.SQRT, operands, span=span)


@Rounded
@_elementwise
@native(Apple, air={F16: "libm.sqrt"})
@native(NV, nvvm={F16: "header.cuda_fp16.__half.hsqrt", BF16: "header.cuda_bf16.__nv_bfloat16.hsqrt"})
@native(NV, requires=[Feature.FLOAT128], nvvm={F128: "header.builtin.__float128.__nv_fp128_sqrt"})
@compose(_sqrt, CPU, operands=frozenset({F16}))
@compose(_sqrt, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def sqrt[F: fp](x: F) -> F:
    """IEEE square root; a domain error returns NaN, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (sqrt needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.sqrt")


@add_row(sqrt, AMD, Intel, operands=frozenset({F32}))
def _sqrt_composed_row[F: fp](x: F) -> F:
    return sqrt_composed(x)


@sqrt.on
def _(x: f16 | bf16):
    """The square root of a half through f32, rounded once, where its device has no half function of its own."""
    return sqrt(x.to(f32)).to(x.dtype)


@kernel
def _from_parts[C: cfp](x: C) -> C:
    """The principal square root, cut along the negative real axis."""
    largest = math.max(math.abs(x.real), math.abs(x.imag))
    tiny, huge = largest < 7.888609052210118e-31, largest > 1.2676506002282294e30
    up, down = x.real.dtype(281474976710656.0), x.real.dtype(3.552713678800501e-15)
    scale = up if tiny else down if huge else x.real.dtype(1.0)
    unscale = x.real.dtype(5.960464477539063e-08) if tiny else x.real.dtype(16777216.0) if huge else x.real.dtype(1.0)
    real, imag = x.real * scale, x.imag * scale
    size = math.hypot(real, imag)
    root = math.sqrt(math.abs(real) * 0.5 + size * 0.5) * unscale
    other = x.imag / (root + root)
    right = x.dtype(root, other)
    left = x.dtype(math.abs(other), math.copysign(root, imag))
    regular = right if real >= 0.0 else left
    zero = x.dtype(0.0, x.imag)
    lifted = x.dtype(math.inf, x.imag)
    flat = x.dtype(x.real, math.copysign(0.0, imag)) if real > 0.0 else x.dtype(0.0, math.copysign(math.inf, imag))
    special = lifted if math.isinf(x.imag) else flat if math.isinf(x.real) and imag == imag else regular
    return zero if largest == 0.0 else special


@sqrt.on
def _[C: (c64, c128)](x: C):
    """The principal square root of a complex value, from its parts. A `c32` computes in `c64` and rounds once."""
    return _from_parts(x)


@kernel
def _ordinary[C: cfp](x: C) -> C:
    """The principal square root of one complex value, with no scaling and no length function from 1e-13 to 1e18."""
    real, imag = x.real, x.imag
    largest = math.max(math.abs(real), math.abs(imag))
    if largest >= 1.0e-13 and largest <= 1.0e18:
        root = sqrt((math.abs(real) + sqrt(real * real + imag * imag)) * 0.5)
        other = imag / (root + root)
        return x.dtype(root, other) if real >= 0.0 else x.dtype(math.abs(other), math.copysign(root, imag))
    return _from_parts(x)


@sqrt.on(scalar=True)
def _[C: (c64, c128)](x: C):
    """The principal root of one complex value: the row for any operand, with the ordinary range computed alone."""
    return _ordinary(x)


@sqrt.on
def _[I: Integer](x: I):
    """The square root of an integer, rounded to the nearest integer of its type; a negative x raises ValueError."""
    if x < 0:
        raise ValueError("the square root of an integer below zero is no number")
    wide = x.to(u64)
    near = math.rint(sqrt(wide.to(f32))).to(u64)
    stepped = (near + wide // math.max(near, u64(1))) >> 1 if wide > 4294967295 else near
    off = (wide - stepped * stepped).to(i64)
    reach = stepped.to(i64)
    above = u64(1) if off > reach else u64(0)
    below = u64(1) if (off <= -reach) & (reach > 0) else u64(0)
    return (stepped + above - below).to(x.dtype)


@sqrt.on
def _[Q: frac](x: Q):
    """The square root of a fraction, as a fraction of its type: the float value on a power-of-two denominator."""
    return _dyadic(sqrt(x.to(x.dtype.fp)), x)
