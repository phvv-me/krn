"""Device number types as short lowercase generics, the way Rust names its primitives: u8 and f32 are aliases.

    uint[L[3]]        an unsigned 3-bit integer      u3 = uint[L[3]] is the alias, u8 and u32 the same way
    sint[L[8]]        a signed 8-bit integer         (`int` is taken by Python, so signed is `sint`)
    fp[L[5], L[10]]   exponent bits, mantissa bits, and a convention that defaults to ieee: f16
    cfp[f32]          a pair of floats: c64

Arithmetic is closed inside one type (`uint[W] + uint[W]` raises OverflowError outside 0..2**W-1) and a Python literal
adopts the type, so unlike floats or unlike integers never mix, a static error in ty and pyrefly. An integer meeting a
float takes its type, by C's usual arithmetic conversions, and f32 beside a Python float. A float of fewer than 16 bits
(fp8, fp6, fp4, e8m0) is stored and converted, not computed: `.to(T.f32)` is its arithmetic, and capture refuses the
rest. `+=` widens a narrower float to its accumulator and a store rounds once to its tensor's type; other float
conversions are explicit. Aliases are plain assignments because a `type` alias is not callable at runtime. `uint[3]`
also works at runtime but static checkers reject the bare int, so write `uint[L[3]]` or the alias. The format parameters
are invariant through `_format`, which declares them, since the checkers infer a phantom parameter loosely.

The types register with the `numbers` ABCs (`Integral`, `Real`, `Complex`) and do not inherit from `int` or `float`:
registration answers `isinstance` at run time, while a subclass would let `u8 + u32` pass both checkers and make
`2 * n` an `int` in pyrefly (notes/round9/numbers-decision.md). Hence `Idx` (any integer width), the one static
spelling that `int` cannot give.
"""

import numbers
from abc import ABC, abstractmethod
from enum import StrEnum, auto
from typing import ClassVar, Literal, Self, get_args, get_origin, overload

from ..._internals.dataclass import node
from ...errors import TargetError
from ...facts.targets import Dtype, Feature, Target
from .integer import Integer, i8x4, i16x2, i32, i64, sint, u8x4, u16x2, u64, uint
from .rational import frac
from .scalar import L, Ordered, Scalar, host_arithmetic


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
    """Float operators shared by concrete formats and bounded dtype parameters.

    Invariant format parameters reject mixed widths in both checkers; `Self` preserves the caller's bounded type.
    A bare `FloatingPoint` bound admits any format.
    """

    # No runtime value: pins the phantom format parameters invariant for the checkers.
    _format: tuple[E, M, S]
    # No runtime values: the facts of a format, which a kernel reads from the type of a value at capture
    # (`x.dtype.eps`) and the host reads with `T.info`.
    bits: ClassVar[int]
    eps: ClassVar[float]
    tiny: ClassVar[float]

    @property
    def short_name(self) -> str:
        return name_of(self.dtype)

    @overload
    def __add__(self, other: FloatingPoint[E, M, S] | Integer | float) -> Self: ...
    @overload
    def __add__(self, other: complex) -> cfp[Self]: ...
    def __add__(self, other: FloatingPoint[E, M, S] | Integer | complex) -> Self | cfp[Self]:
        """The sum in the operand's type, or the complex value of its parts beside a complex literal."""
        return host_arithmetic(self)

    @overload
    def __radd__(self, other: Integer | float) -> Self: ...
    @overload
    def __radd__(self, other: complex) -> cfp[Self]: ...
    def __radd__(self, other: Integer | complex) -> Self | cfp[Self]:
        return host_arithmetic(self)

    @overload
    def __sub__(self, other: FloatingPoint[E, M, S] | Integer | float) -> Self: ...
    @overload
    def __sub__(self, other: complex) -> cfp[Self]: ...
    def __sub__(self, other: FloatingPoint[E, M, S] | Integer | complex) -> Self | cfp[Self]:
        """The difference in the operand's type, or the complex value of its parts beside a complex literal."""
        return host_arithmetic(self)

    @overload
    def __rsub__(self, other: Integer | float) -> Self: ...
    @overload
    def __rsub__(self, other: complex) -> cfp[Self]: ...
    def __rsub__(self, other: Integer | complex) -> Self | cfp[Self]:
        return host_arithmetic(self)

    @overload
    def __mul__(self, other: FloatingPoint[E, M, S] | Integer | float) -> Self: ...
    @overload
    def __mul__(self, other: complex) -> cfp[Self]: ...
    def __mul__(self, other: FloatingPoint[E, M, S] | Integer | complex) -> Self | cfp[Self]:
        """The product in the operand's type, or the complex value of its parts beside a complex literal."""
        return host_arithmetic(self)

    @overload
    def __rmul__(self, other: Integer | float) -> Self: ...
    @overload
    def __rmul__(self, other: complex) -> cfp[Self]: ...
    def __rmul__(self, other: Integer | complex) -> Self | cfp[Self]:
        return host_arithmetic(self)

    @overload
    def __truediv__(self, other: FloatingPoint[E, M, S] | Integer | float) -> Self: ...
    @overload
    def __truediv__(self, other: complex) -> cfp[Self]: ...
    def __truediv__(self, other: FloatingPoint[E, M, S] | Integer | complex) -> Self | cfp[Self]:
        """The quotient in the operand's type, or the complex value of its parts beside a complex literal."""
        return host_arithmetic(self)

    @overload
    def __rtruediv__(self, other: Integer | float) -> Self: ...
    @overload
    def __rtruediv__(self, other: complex) -> cfp[Self]: ...
    def __rtruediv__(self, other: Integer | complex) -> Self | cfp[Self]:
        return host_arithmetic(self)

    def __pow__(self, exponent: FloatingPoint[E, M, S] | float) -> Self:
        return host_arithmetic(self)

    def __rpow__(self, base: float) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __abs__(self) -> Self:
        return host_arithmetic(self)

    def __floordiv__(self, other: FloatingPoint[E, M, S] | float) -> Self:
        return host_arithmetic(self)

    def __rfloordiv__(self, other: float) -> Self:
        return host_arithmetic(self)

    def __mod__(self, other: FloatingPoint[E, M, S] | float) -> Self:
        return host_arithmetic(self)

    def __rmod__(self, other: float) -> Self:
        return host_arithmetic(self)


class fp[E: int, M: int, S = ieee](FloatingPoint[E, M, S]):
    """Floating point of E exponent bits, M mantissa bits and special-value convention S.

    The class also holds the selectors that let a kernel be a template over "which float": `fp.emax(8)` and `fp.mmax(8)`
    are the 8-bit float with the most exponent or the most mantissa bits (e5m2 and e4m3). They resolve against the
    target when the kernel is first launched. The limits of a type are `T.info(...)`, not a selector.
    """

    @staticmethod
    def emax(bits: int) -> Selector:
        """The `bits`-wide float with the most exponent bits that the target has: e5m2 for 8, bfloat16 for 16."""
        return FloatPick(Extreme.MOST_EXPONENT, bits)

    @staticmethod
    def mmax(bits: int) -> Selector:
        """The `bits`-wide float with the most mantissa bits that the target has: e4m3 for 8, float16 for 16."""
        return FloatPick(Extreme.MOST_MANTISSA, bits)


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
        """A sum with a value of the same complex type, a real of the type of the parts or a Python number.

        A real number takes a zero imaginary part, and a complex literal such as `1j` gives its 2 parts. The other
        operators take the same operands."""
        return host_arithmetic(self)

    def __radd__(self, other: F | complex) -> Self:
        return host_arithmetic(self)

    def __sub__(self, other: Self | F | complex) -> Self:
        return host_arithmetic(self)

    def __rsub__(self, other: F | complex) -> Self:
        return host_arithmetic(self)

    def __mul__(self, other: Self | F | complex) -> Self:
        return host_arithmetic(self)

    def __rmul__(self, other: F | complex) -> Self:
        return host_arithmetic(self)

    def __truediv__(self, other: Self | F | complex) -> Self:
        """The quotient by Smith's method, in NumPy's order of operations."""
        return host_arithmetic(self)

    def __rtruediv__(self, other: F | complex) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def conj(self) -> Self:
        return host_arithmetic(self)

    def __abs__(self) -> F:
        return host_arithmetic(self)


# Device types register so isinstance(x, numbers.Integral) holds and math.sqrt(x) works through __float__.
# Inheriting int instead would make mixed widths pass the checkers.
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
# the other floats of 3 to 7 bits, every code a number, as the formats above are: each exponent and
# mantissa width that fits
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


class Selector(ABC):
    """A type that the target chooses when a kernel is captured, such as `fp.emax(8)` or `acc(f16)`.

    A selector may stand wherever a dtype is accepted (`zeros`, `to`, `Device.empty`, a template's configuration).
    Statically its element type is the common base `FloatingPoint`, because the checker cannot know the target.
    """

    @abstractmethod
    def resolve(self, target: Target) -> type[Scalar]: ...


class Extreme(StrEnum):
    MOST_EXPONENT = auto()
    MOST_MANTISSA = auto()


@node
class FloatInfo:
    dtype: type[Scalar]
    bits: int
    exponent: int
    mantissa: int


FLOATS: dict[Dtype, FloatInfo] = {
    Dtype.F64: FloatInfo(f64, 64, 11, 52),
    Dtype.F32: FloatInfo(f32, 32, 8, 23),
    Dtype.BF16: FloatInfo(bf16, 16, 8, 7),
    Dtype.F16: FloatInfo(f16, 16, 5, 10),
    Dtype.F8E4M3FN: FloatInfo(f8e4m3fn, 8, 4, 3),
    Dtype.F8E4M3FNUZ: FloatInfo(f8e4m3fnuz, 8, 4, 3),
    Dtype.F8E5M2: FloatInfo(f8e5m2, 8, 5, 2),
    Dtype.F8E5M2FNUZ: FloatInfo(f8e5m2fnuz, 8, 5, 2),
    Dtype.F4E2M1: FloatInfo(f4e2m1, 4, 2, 1),
}


def product_type(left: type[fp], right: type[fp]) -> type[fp]:
    """Choose an input dtype that losslessly holds the other, falling back to f32 for incomparable formats."""
    return right if widens_to(left, right) else left if widens_to(right, left) else f32


def widens_to(source: type[Scalar], target: type[Scalar]) -> bool:
    """Whether every source value is exactly representable in target.

    IEEE floats need at least as many exponent and mantissa bits. Integers need a containing range; a float holds
    an integer when its significand holds all of that integer's bits. Other format conventions require conversion.
    """
    if source == target:
        return True
    floats: dict[type[Scalar], FloatInfo] = {
        info.dtype: info for info in FLOATS.values() if get_args(info.dtype)[2] is ieee
    }
    source_float, target_float = floats.get(source), floats.get(target)
    if source_float is not None and target_float is not None:
        return source_float.exponent <= target_float.exponent and source_float.mantissa <= target_float.mantissa
    source_origin, target_origin = get_origin(source), get_origin(target)
    if source_origin not in (uint, sint):
        return False
    source_bits = get_args(get_args(source)[0])[0]
    if target_float is not None:
        return source_bits <= target_float.mantissa + 1
    if target_origin not in (uint, sint):
        return False
    target_bits = get_args(get_args(target)[0])[0]
    return (
        source_bits <= target_bits
        if source_origin is target_origin
        else source_origin is uint and target_origin is sint and source_bits < target_bits
    )


@node
class FloatPick(Selector):
    """The float of the target that has the most exponent or mantissa bits at a given width.

    Candidates are the float formats the target holds and converts in hardware (`Target.storage`), plus float32, which
    every target computes in. Float64 counts only where the target has it. Ties go to more mantissa bits.
    """

    by: Extreme
    bits: int | None = None

    def resolve(self, target: Target) -> type[Scalar]:
        candidates = [info for token, info in FLOATS.items() if token in target.storage or token is Dtype.F32]
        if Feature.FLOAT64 not in target.features:
            candidates = [info for info in candidates if info.bits != 64]
        if self.bits is not None:
            candidates = [info for info in candidates if info.bits == self.bits]
        if not candidates:
            width = "" if self.bits is None else f"{self.bits}-bit "
            raise TargetError(
                f"a {width}float selector",
                target.arch,
                f"the target stores no {width}float, so the selector has nothing to pick",
                f"name the float type this target stores, such as T.f32, or launch the kernel on a target that stores "
                f"a {width}float",
            )
        match self.by:
            case Extreme.MOST_EXPONENT:
                best = max(candidates, key=lambda info: info.exponent)
            case Extreme.MOST_MANTISSA:
                best = max(candidates, key=lambda info: info.mantissa)
        return best.dtype


@node
class Accumulator(Selector):
    """The type a sum of products of `of` is kept in: float64 for float64, float32 for other floats, and for integers
    the narrowest of int32, int64 or uint64 that holds every value, so a wider policy never narrows."""

    of: type[Scalar] | Selector

    def resolve(self, target: Target) -> type[Scalar]:
        inner = self.of.resolve(target) if isinstance(self.of, Selector) else self.of
        if isinstance(origin := get_origin(inner), type) and issubclass(origin, Integer):
            return i32 if widens_to(inner, i32) else i64 if widens_to(inner, i64) else u64
        return f64 if inner == f64 else f32


@overload
def acc(dtype: Selector) -> Selector: ...
@overload
def acc(dtype: type[fp]) -> type[fp]: ...
@overload
def acc(dtype: type[FloatingPoint]) -> type[FloatingPoint]: ...
@overload
def acc(dtype: type[Integer]) -> type[Integer]: ...
@overload
def acc(dtype: type[Scalar]) -> type[Scalar]: ...
def acc(dtype: Selector | type[Scalar]) -> Selector | type[Scalar]:
    """The accumulator type of `dtype`: `acc(f16)` is `f32`, and `acc(fp.mmax(16))` follows the selector."""
    return Accumulator(dtype) if isinstance(dtype, Selector) else Accumulator(dtype).resolve(Target.of("sm_90a"))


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
    known = {(15, 112): "f128", (11, 52): "f64", (8, 23): "f32", (5, 10): "f16", (8, 7): "bf16", (8, 0): "e8m0"}
    convention = getattr(args[2], "__name__", "ieee")
    return known.get((exponent, mantissa)) or f"f{1 + exponent + mantissa}e{exponent}m{mantissa}" + (
        "" if convention in ("ieee", "nonan") else convention
    )
