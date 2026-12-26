import numbers
from functools import cache
from typing import ClassVar, Literal, Self, get_args, get_origin, overload

from .integer import Integer, i8x4, i16x2, i32, i64, sint, u8x4, u16x2, u64, uint
from .rational import frac
from .scalar import L, Ordered, Scalar, host_arithmetic

SHORT = {(15, 112): "f128", (11, 52): "f64", (8, 23): "f32", (5, 10): "f16", (8, 7): "bf16", (8, 0): "e8m0"}


class ieee:
    """All-ones exponent is infinity or NaN: f16, bf16, f32, f64, e5m2."""


class fn:
    """Finite: only the all-ones pattern is NaN: e4m3fn (the OCP fp8 used by NVIDIA)."""


class fnuz:
    """Finite, one NaN code, no negative zero, bias plus one: the fp8 of AMD gfx942 (Sirius)."""


class fnu:
    """Unsigned finite, all-ones is NaN: e8m0 scales, ue5m3."""


class nonan:
    """Every code is a number: e2m1, e2m3, e3m2."""


class FloatingPoint[E: int, M: int, S](Ordered):
    """Float operators shared by concrete formats and bounded dtype parameters."""

    _format: tuple[E, M, S]
    bits: ClassVar[int]
    eps: ClassVar[float]
    tiny: ClassVar[float]

    @property
    def short_name(self) -> str:
        return name_of(self.dtype)

    @overload
    def __add__(self, other: FloatingPoint[E, M, S] | Integer | float) -> Self: ...
    @overload
    def __add__(self, other: FloatingPoint) -> FloatingPoint: ...
    @overload
    def __add__(self, other: complex) -> cfp[Self]: ...
    def __add__(self, other: FloatingPoint | Integer | complex) -> FloatingPoint | cfp[Self]:
        """An arithmetic operator gives the operand's type, or the complex value of its parts beside a complex literal.

        Beside a float of another format it is the one of the two that holds the other, which the compiler names
        (CONTRIBUTING rule 53); the type here is then any float."""
        return host_arithmetic(self)

    @overload
    def __radd__(self, other: Integer | float) -> Self: ...
    @overload
    def __radd__(self, other: complex) -> cfp[Self]: ...
    def __radd__(self, other: Integer | complex) -> Self | cfp[Self]:
        return host_arithmetic(self)

    def __pow__(self, exponent: FloatingPoint[E, M, S] | float) -> Self:
        return host_arithmetic(self)

    def __rpow__(self, base: float) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    __sub__ = __mul__ = __truediv__ = __add__

    __rsub__ = __rmul__ = __rtruediv__ = __radd__

    __floordiv__ = __mod__ = __pow__

    __rfloordiv__ = __rmod__ = __rpow__

    __abs__ = __neg__


class fp[E: int, M: int, S = ieee](FloatingPoint[E, M, S]):
    """Floating point of E exponent bits, M mantissa bits and special-value convention S."""


class cfp[F: FloatingPoint](Scalar):
    """A pair of floats of one type."""

    real: F
    imag: F

    @property
    def short_name(self) -> str:
        return name_of(self.dtype)

    def __init__(self, real: F | float, imag: F | float = 0.0) -> None:
        """A complex pair is built inside a kernel; a host box refuses construction and names the type."""
        raise TypeError("T.cfp values are built inside a kernel: write the pair there, not on the host")

    def __add__(self, other: Self | F | complex) -> Self:
        """A sum with a value of the same complex type, a real of the type of the parts or a Python number."""
        return host_arithmetic(self)

    def __radd__(self, other: F | complex) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __abs__(self) -> F:
        return host_arithmetic(self)

    __sub__ = __mul__ = __truediv__ = __add__

    __rsub__ = __rmul__ = __rtruediv__ = __radd__

    conj = __neg__


numbers.Real.register(FloatingPoint)
numbers.Complex.register(cfp)


f128 = fp[L[15], L[112], ieee]
f64 = fp[L[11], L[52], ieee]
f32 = fp[L[8], L[23], ieee]
f16 = fp[L[5], L[10], ieee]
bf16 = fp[L[8], L[7], ieee]
f8e5m2 = fp[L[5], L[2], ieee]
f8e4m3fn = fp[L[4], L[3], fn]
f8e4m3fnuz = fp[L[4], L[3], fnuz]
f8e5m2fnuz = fp[L[5], L[2], fnuz]
f8e3m4 = fp[L[3], L[4], ieee]
f6e3m2 = fp[L[3], L[2], nonan]
f6e2m3 = fp[L[2], L[3], nonan]
f4e2m1 = fp[L[2], L[1], nonan]
f3e1m1 = fp[L[1], L[1], nonan]
f4e1m2 = fp[L[1], L[2], nonan]
f5e1m3 = fp[L[1], L[3], nonan]
f5e2m2 = fp[L[2], L[2], nonan]
f5e3m1 = fp[L[3], L[1], nonan]
f6e4m1 = fp[L[4], L[1], nonan]
f7e2m4 = fp[L[2], L[4], nonan]
f7e3m3 = fp[L[3], L[3], nonan]
f7e4m2 = fp[L[4], L[2], nonan]
f7e5m1 = fp[L[5], L[1], nonan]
e8m0 = fp[L[8], L[0], fnu]

c8 = cfp[f4e2m1]
c16 = cfp[f8e4m3fn]
c32 = cfp[f16]
c64 = cfp[f32]
c128 = cfp[f64]


class FloatPacked(Scalar):
    """Lanes of IEEE floats in one 32-bit word, low lane first. A word is loaded, stored and copied; lane arithmetic on
    it is refused until it is admitted, and a word never reads as its lanes implicitly."""


class f16x2(FloatPacked):
    """Two IEEE half lanes."""


class bf16x2(FloatPacked):
    """Two bfloat16 lanes."""


class f4e2m1x2(Scalar):
    """Two e2m1 codes in one byte, low nibble first: a read-only device element. A host array of float4_e2m1fn is
    packed into it when it is passed to a parameter declared with this type, and a store into it is refused."""


PACKED: tuple[type[Scalar], ...] = (i8x4, u8x4, i16x2, u16x2, f16x2, bf16x2, f4e2m1x2)


JOINED: tuple[type[fp], ...] = (f8e5m2, f16, bf16, f32, f64)
"""The floats that join in the one that holds the other, where one does."""


def product_type(left: type[fp], right: type[fp]) -> type[fp]:
    """Choose an input dtype that losslessly holds the other, falling back to f32 for incomparable formats."""
    return right if widens_to(left, right) else left if widens_to(right, left) else f32


def _widths(dtype: type[Scalar]) -> tuple[int, int] | None:
    """The exponent and mantissa bits of a float that joins, None for any other type."""
    if dtype not in JOINED:
        return None
    exponent, mantissa, _ = get_args(dtype)
    return get_args(exponent)[0], get_args(mantissa)[0]


def widens_to(source: type[Scalar], target: type[Scalar]) -> bool:
    """Whether every source value is exactly representable in target."""
    if source == target:
        return True
    source_float, target_float = _widths(source), _widths(target)
    if source_float is not None and target_float is not None:
        return source_float[0] <= target_float[0] and source_float[1] <= target_float[1]
    source_origin, target_origin = get_origin(source), get_origin(target)
    if source_origin not in (uint, sint):
        return False
    source_bits = get_args(get_args(source)[0])[0]
    if target_float is not None:
        return source_bits <= target_float[1] + 1
    if target_origin not in (uint, sint):
        return False
    target_bits = get_args(get_args(target)[0])[0]
    return (
        source_bits <= target_bits
        if source_origin is target_origin
        else source_origin is uint and target_origin is sint and source_bits < target_bits
    )


@overload
def acc(dtype: type[fp]) -> type[fp]: ...
@overload
def acc(dtype: type[FloatingPoint]) -> type[FloatingPoint]: ...
@overload
def acc(dtype: type[Integer]) -> type[Integer]: ...
@overload
def acc(dtype: type[Scalar]) -> type[Scalar]: ...
def acc(dtype: type[Scalar]) -> type[Scalar]:
    """The type a sum of products of `dtype` is kept in: float64 for float64, float32 for other floats, and for integers
    the narrowest of int32, int64 or uint64 that holds every value."""
    if isinstance(origin := get_origin(dtype), type) and issubclass(origin, Integer):
        return i32 if widens_to(dtype, i32) else i64 if widens_to(dtype, i64) else u64
    return f64 if dtype == f64 else f32


@cache
def name_of(dtype: type[Scalar]) -> str:
    """The short name of a type: `f16`, `bf16`, `u3`, `f8e4m3fn`, `f4e2m1`, `c64`, `q64` or `u8x4`."""
    if dtype in PACKED:
        return dtype.__name__
    origin, args = get_origin(dtype), get_args(dtype)
    widths = [get_args(arg)[0] for arg in args if get_origin(arg) is Literal]
    if origin is uint:
        return f"u{widths[0]}"
    if origin is sint:
        return f"i{widths[0]}"
    if origin is frac:
        return f"q{2 * get_args(get_args(args[0])[0])[0]}"
    if origin is cfp:
        inner = [get_args(arg)[0] for arg in get_args(args[0]) if get_origin(arg) is Literal]
        return f"c{2 * (1 + sum(inner))}"
    exponent, mantissa = widths
    convention = getattr(args[2], "__name__", "ieee")
    return SHORT.get((exponent, mantissa)) or f"f{1 + exponent + mantissa}e{exponent}m{mantissa}" + (
        "" if convention in ("ieee", "nonan") else convention
    )
