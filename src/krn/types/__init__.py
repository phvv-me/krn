"""T: every element type and every type selector under one short name.

    from krn import T

    T.f16, T.bf16, T.f8e4m3fn, T.u8, T.i32, T.c64      concrete types (T.fp[...], T.uint[...] build any width)
    T.info(T.f16).max, T.info(T.u8).min                 the limits: bits, min, max; a float adds eps, tiny, resolution
    T.fp.emax(8), T.fp.mmax(8)                          the 8-bit float with the most exponent or mantissa bits
    T.acc(T.f16)                                        the accumulator type of a type or of a selector
    T.vf32, T.mi8                                       a vector or matrix of a short type name: Vector[f32]
    T.vfp, T.mint                                       a vector of any float, a matrix of any integer

Selectors resolve against the target when a kernel is first launched, so a template written once runs in FP4 on
Blackwell, FNUZ FP8 on Sirius, FP16 on an A100 and FP32 on an AVX2 CPU. `T.name(t)` is the short name of any type.

`from krn.types import f32, u32` gives the same types by their short names, and `Idx` is any integer, for the parameter
that is an index: it takes the width of the argument, so a loop variable or a `1` needs no conversion.
"""

from krn.frontend import memory as _memory

from .classes import Class, finite, inf, nan, negative, normal, positive, quiet, signaling, subnormal, zero
from .info import FloatInfo, IntInfo, info
from .method import Method
from .numbers.floating import (
    FloatingPoint,
    Selector,
    acc,
    bf16,
    bf16x2,
    c8,
    c16,
    c32,
    c64,
    c128,
    cfp,
    e8m0,
    f3e1m1,
    f4e1m2,
    f4e2m1,
    f4e2m1x2,
    f5e1m3,
    f5e2m2,
    f5e3m1,
    f6e2m3,
    f6e3m2,
    f6e4m1,
    f7e2m4,
    f7e3m3,
    f7e4m2,
    f7e5m1,
    f8e3m4,
    f8e4m3fn,
    f8e4m3fnuz,
    f8e5m2,
    f8e5m2fnuz,
    f16,
    f16x2,
    f32,
    f64,
    f128,
    fn,
    fnu,
    fnuz,
    fp,
    ieee,
    name_of,
    nonan,
)
from .numbers.integer import (
    Idx,
    Integer,
    Packed,
    i1,
    i2,
    i3,
    i4,
    i5,
    i6,
    i7,
    i8,
    i8x4,
    i16,
    i16x2,
    i32,
    i64,
    sint,
    u1,
    u2,
    u3,
    u4,
    u5,
    u6,
    u7,
    u8,
    u8x4,
    u16,
    u16x2,
    u32,
    u64,
    uint,
)
from .numbers.rational import frac, q16, q32, q64, q128
from .numbers.scalar import L, Ordered, Scalar
from .rounding import Rounding, ra, rd, rn, ru, rz

name = name_of
Float = FloatingPoint

# The number sets, spelt with double-struck letters and folded to N, Z, R, C and B, nest as in mathematics (N in Z in R
# in C), with the booleans B beside them. They hold krn's number types only, so a set bounds a type parameter, and that
# parameter may be the element of a Tile or a Tensor. A Python literal is no member: a function that takes one beside a
# typed operand says so in its signature (`y: X | float`), and the literal takes the operand's type. The set says which
# numbers a function is about; its table says which types lower on a target, and refuses the rest by name.
#
# The integers and the reals are classes of the hierarchy (`Integer`, and `Ordered` above it and the floats), not
# unions: a parameter bounded by a union does not compute in a body, since a checker tries every pair of its members.
ℕ = uint
ℤ = Integer
ℝ = Ordered
ℚ = frac
ℂ = ℝ | cfp
𝔹 = u1


def is_instance(value: Scalar | int | float, dtype: type[Scalar]) -> bool:
    """Whether a host value is a box of `dtype`: `isinstance` cannot ask it of a subscripted alias such as `T.u8`."""
    return isinstance(value, Scalar) and value.dtype == dtype


# The vector and matrix aliases name the frontend's Vector and Matrix, which import this package: a PEP 695 value is
# evaluated on first use, so the reference below waits until both modules have finished loading.
type vf16 = _memory.Vector[f16]
type vbf16 = _memory.Vector[bf16]
type vf32 = _memory.Vector[f32]
type vf64 = _memory.Vector[f64]
type vf8e4m3fn = _memory.Vector[f8e4m3fn]
type vf8e4m3fnuz = _memory.Vector[f8e4m3fnuz]
type vf8e5m2 = _memory.Vector[f8e5m2]
type vf8e5m2fnuz = _memory.Vector[f8e5m2fnuz]
type vf6e2m3 = _memory.Vector[f6e2m3]
type vf6e3m2 = _memory.Vector[f6e3m2]
type vf4e2m1 = _memory.Vector[f4e2m1]
type ve8m0 = _memory.Vector[e8m0]
type vq64 = _memory.Vector[q64]
type vc8 = _memory.Vector[c8]
type vc16 = _memory.Vector[c16]
type vc32 = _memory.Vector[c32]
type vc64 = _memory.Vector[c64]
type vc128 = _memory.Vector[c128]
type vu1 = _memory.Vector[u1]
type vu2 = _memory.Vector[u2]
type vu3 = _memory.Vector[u3]
type vu4 = _memory.Vector[u4]
type vu5 = _memory.Vector[u5]
type vu6 = _memory.Vector[u6]
type vu7 = _memory.Vector[u7]
type vu8 = _memory.Vector[u8]
type vu16 = _memory.Vector[u16]
type vu32 = _memory.Vector[u32]
type vu64 = _memory.Vector[u64]
type vi2 = _memory.Vector[i2]
type vi3 = _memory.Vector[i3]
type vi4 = _memory.Vector[i4]
type vi8 = _memory.Vector[i8]
type vi16 = _memory.Vector[i16]
type vi32 = _memory.Vector[i32]
type vi64 = _memory.Vector[i64]
type vi8x4 = _memory.Vector[i8x4]
type vu8x4 = _memory.Vector[u8x4]
type vi16x2 = _memory.Vector[i16x2]
type vu16x2 = _memory.Vector[u16x2]
type vf16x2 = _memory.Vector[f16x2]
type vbf16x2 = _memory.Vector[bf16x2]
type vfp = _memory.Vector[fp]
type vint = _memory.Vector[Integer]
type mf16 = _memory.Matrix[f16]
type mbf16 = _memory.Matrix[bf16]
type mf32 = _memory.Matrix[f32]
type mf64 = _memory.Matrix[f64]
type mf8e4m3fn = _memory.Matrix[f8e4m3fn]
type mf8e4m3fnuz = _memory.Matrix[f8e4m3fnuz]
type mf8e5m2 = _memory.Matrix[f8e5m2]
type mf8e5m2fnuz = _memory.Matrix[f8e5m2fnuz]
type mf6e2m3 = _memory.Matrix[f6e2m3]
type mf6e3m2 = _memory.Matrix[f6e3m2]
type mf4e2m1 = _memory.Matrix[f4e2m1]
type me8m0 = _memory.Matrix[e8m0]
type mq64 = _memory.Matrix[q64]
type mc8 = _memory.Matrix[c8]
type mc16 = _memory.Matrix[c16]
type mc32 = _memory.Matrix[c32]
type mc64 = _memory.Matrix[c64]
type mc128 = _memory.Matrix[c128]
type mu1 = _memory.Matrix[u1]
type mu2 = _memory.Matrix[u2]
type mu3 = _memory.Matrix[u3]
type mu4 = _memory.Matrix[u4]
type mu5 = _memory.Matrix[u5]
type mu6 = _memory.Matrix[u6]
type mu7 = _memory.Matrix[u7]
type mu8 = _memory.Matrix[u8]
type mu16 = _memory.Matrix[u16]
type mu32 = _memory.Matrix[u32]
type mu64 = _memory.Matrix[u64]
type mi2 = _memory.Matrix[i2]
type mi3 = _memory.Matrix[i3]
type mi4 = _memory.Matrix[i4]
type mi8 = _memory.Matrix[i8]
type mi16 = _memory.Matrix[i16]
type mi32 = _memory.Matrix[i32]
type mi64 = _memory.Matrix[i64]
type mi8x4 = _memory.Matrix[i8x4]
type mu8x4 = _memory.Matrix[u8x4]
type mi16x2 = _memory.Matrix[i16x2]
type mu16x2 = _memory.Matrix[u16x2]
type mf16x2 = _memory.Matrix[f16x2]
type mbf16x2 = _memory.Matrix[bf16x2]
type mfp = _memory.Matrix[fp]
type mint = _memory.Matrix[Integer]


__all__ = [
    "B",
    "C",
    "Class",
    "Float",
    "FloatInfo",
    "FloatingPoint",
    "Idx",
    "IntInfo",
    "Integer",
    "L",
    "Method",
    "N",
    "Packed",
    "Q",
    "R",
    "Rounding",
    "Scalar",
    "Selector",
    "Z",
    "acc",
    "bf16",
    "bf16x2",
    "c8",
    "c16",
    "c32",
    "c64",
    "c128",
    "cfp",
    "e8m0",
    "f3e1m1",
    "f4e1m2",
    "f4e2m1",
    "f4e2m1x2",
    "f5e1m3",
    "f5e2m2",
    "f5e3m1",
    "f6e2m3",
    "f6e3m2",
    "f6e4m1",
    "f7e2m4",
    "f7e3m3",
    "f7e4m2",
    "f7e5m1",
    "f8e3m4",
    "f8e4m3fn",
    "f8e4m3fnuz",
    "f8e5m2",
    "f8e5m2fnuz",
    "f16",
    "f16x2",
    "f32",
    "f64",
    "f128",
    "finite",
    "fn",
    "fnu",
    "fnuz",
    "fp",
    "frac",
    "i1",
    "i2",
    "i3",
    "i4",
    "i5",
    "i6",
    "i7",
    "i8",
    "i8x4",
    "i16",
    "i16x2",
    "i32",
    "i64",
    "ieee",
    "inf",
    "info",
    "is_instance",
    "mbf16",
    "mbf16x2",
    "mc8",
    "mc16",
    "mc32",
    "mc64",
    "mc128",
    "me8m0",
    "mf4e2m1",
    "mf6e2m3",
    "mf6e3m2",
    "mf8e4m3fn",
    "mf8e4m3fnuz",
    "mf8e5m2",
    "mf8e5m2fnuz",
    "mf16",
    "mf16x2",
    "mf32",
    "mf64",
    "mfp",
    "mi2",
    "mi3",
    "mi4",
    "mi8",
    "mi8x4",
    "mi16",
    "mi16x2",
    "mi32",
    "mi64",
    "mint",
    "mq64",
    "mu1",
    "mu2",
    "mu3",
    "mu4",
    "mu5",
    "mu6",
    "mu7",
    "mu8",
    "mu8x4",
    "mu16",
    "mu16x2",
    "mu32",
    "mu64",
    "name",
    "nan",
    "negative",
    "nonan",
    "normal",
    "positive",
    "q16",
    "q32",
    "q64",
    "q128",
    "quiet",
    "ra",
    "rd",
    "rn",
    "ru",
    "rz",
    "signaling",
    "sint",
    "subnormal",
    "u1",
    "u2",
    "u3",
    "u4",
    "u5",
    "u6",
    "u7",
    "u8",
    "u8x4",
    "u16",
    "u16x2",
    "u32",
    "u64",
    "uint",
    "vbf16",
    "vbf16x2",
    "vc8",
    "vc16",
    "vc32",
    "vc64",
    "vc128",
    "ve8m0",
    "vf4e2m1",
    "vf6e2m3",
    "vf6e3m2",
    "vf8e4m3fn",
    "vf8e4m3fnuz",
    "vf8e5m2",
    "vf8e5m2fnuz",
    "vf16",
    "vf16x2",
    "vf32",
    "vf64",
    "vfp",
    "vi2",
    "vi3",
    "vi4",
    "vi8",
    "vi8x4",
    "vi16",
    "vi16x2",
    "vi32",
    "vi64",
    "vint",
    "vq64",
    "vu1",
    "vu2",
    "vu3",
    "vu4",
    "vu5",
    "vu6",
    "vu7",
    "vu8",
    "vu8x4",
    "vu16",
    "vu16x2",
    "vu32",
    "vu64",
    "zero",
]
