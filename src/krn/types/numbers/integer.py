"""The integer descriptors: `uint[L[W]]` and `sint[L[W]]` with their aliases `u1`..`u64` and `i2`..`i64`, the index
type `Idx`, and the packed words of 8-bit and 16-bit lanes."""

import numbers
from typing import TYPE_CHECKING, ClassVar, Self, get_args, get_origin, overload

from ...frontend.declarations import intercepted_by_capture
from .scalar import L, Ordered, Scalar, host_arithmetic

if TYPE_CHECKING:
    from .floating import FloatingPoint, f32


class Integer(Ordered):
    """Non-generic base of the integer types, which declares every operator the integer types share, so a generic body
    over `Integer` type-checks; the widths add only their own names."""

    # No runtime values: the width of the type, and the float a function of it computes in (the float of its
    # width, f16 for 16 bits and fewer), which a kernel reads at capture: `x.dtype.bits`, `x.dtype.fp`.
    bits: ClassVar[int]
    fp: ClassVar[type[FloatingPoint]]

    def __index__(self) -> int:
        return int(self.value)

    @overload
    def __add__(self, other: Self | int) -> Self: ...
    @overload
    def __add__(self, other: float) -> f32: ...
    def __add__(self, other: Self | float) -> Self | f32:
        return host_arithmetic(self)

    @overload
    def __radd__(self, other: int) -> Self: ...
    @overload
    def __radd__(self, other: float) -> f32: ...
    def __radd__(self, other: float) -> Self | f32:
        return host_arithmetic(self)

    @overload
    def __sub__(self, other: Self | int) -> Self: ...
    @overload
    def __sub__(self, other: float) -> f32: ...
    def __sub__(self, other: Self | float) -> Self | f32:
        return host_arithmetic(self)

    @overload
    def __rsub__(self, other: int) -> Self: ...
    @overload
    def __rsub__(self, other: float) -> f32: ...
    def __rsub__(self, other: float) -> Self | f32:
        return host_arithmetic(self)

    @overload
    def __mul__(self, other: Self | int) -> Self: ...
    @overload
    def __mul__(self, other: float) -> f32: ...
    def __mul__(self, other: Self | float) -> Self | f32:
        return host_arithmetic(self)

    @overload
    def __rmul__(self, other: int) -> Self: ...
    @overload
    def __rmul__(self, other: float) -> f32: ...
    def __rmul__(self, other: float) -> Self | f32:
        return host_arithmetic(self)

    def __truediv__(self, other: float) -> f32:
        return host_arithmetic(self)

    def __rtruediv__(self, other: float) -> f32:
        return host_arithmetic(self)

    def __floordiv__(self, other: Self | int) -> Self:
        return host_arithmetic(self)

    def __rfloordiv__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __mod__(self, other: Self | int) -> Self:
        return host_arithmetic(self)

    def __rmod__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __divmod__(self, other: Self | int) -> tuple[Self, Self]:
        return host_arithmetic(self)

    def __rdivmod__(self, other: int) -> tuple[Self, Self]:
        return host_arithmetic(self)

    def __pow__(self, exponent: int) -> Self:
        """The nonnegative exponent must be known at capture."""
        return host_arithmetic(self)

    def __and__(self, other: Self | int) -> Self:
        return host_arithmetic(self)

    def __rand__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __or__(self, other: Self | int) -> Self:
        return host_arithmetic(self)

    def __ror__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __xor__(self, other: Self | int) -> Self:
        return host_arithmetic(self)

    def __rxor__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __invert__(self) -> Self:
        return host_arithmetic(self)

    def __lshift__(self, other: Integer | int) -> Self:
        return host_arithmetic(self)

    def __rlshift__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __rshift__(self, other: Integer | int) -> Self:
        return host_arithmetic(self)

    def __rrshift__(self, other: int) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __abs__(self) -> Self:
        """Magnitude: an unsigned value is its own, and a signed minimum has none in its type, so it raises
        OverflowError."""
        return host_arithmetic(self)

    @property
    def short_name(self) -> str:
        width = get_args(get_args(self.dtype)[0])[0]
        return f"{'u' if get_origin(self.dtype) is uint else 'i'}{width}"

    def tile(self, size: int, *, origin: int = 0) -> slice:
        """The slice [origin + self * size, origin + self * size + size): the part of a dimension that `self` owns."""
        intercepted_by_capture("Integer.tile")


type Idx = Integer | int


class uint[W: int](Integer):
    """Unsigned integer of W bits. A result outside 0..2**W-1 raises OverflowError; `//` and `%` follow Python."""

    def bit_count(self) -> uint[L[32]]:
        """Count the bit pattern; the result is 32-bit, unlike Python's int."""
        intercepted_by_capture("uint.bit_count")

    def bit_length(self) -> uint[L[32]]:
        """Count bits through the highest set bit; the result is 32-bit, unlike Python's int."""
        intercepted_by_capture("uint.bit_length")


class sint[W: int](Integer):
    """Two's complement integer of W bits. A result outside its range raises OverflowError; `//` and `%` floor as
    Python does, and `divmod(a, b)` is `(a // b, a % b)`."""


# Device types register so isinstance(x, numbers.Integral) holds and math.sqrt(x) works through __float__.
# Inheriting int instead would make mixed widths pass the checkers.
numbers.Integral.register(Integer)


u1 = uint[L[1]]
u2 = uint[L[2]]
u3 = uint[L[3]]
u4 = uint[L[4]]
u5 = uint[L[5]]
u6 = uint[L[6]]
u7 = uint[L[7]]
u8 = uint[L[8]]
u16 = uint[L[16]]
u32 = uint[L[32]]
u64 = uint[L[64]]

i1 = sint[L[1]]
i2 = sint[L[2]]
i3 = sint[L[3]]
i4 = sint[L[4]]
i5 = sint[L[5]]
i6 = sint[L[6]]
i7 = sint[L[7]]
i8 = sint[L[8]]
i16 = sint[L[16]]
i32 = sint[L[32]]
i64 = sint[L[64]]


class Packed(Scalar):
    """Lanes of one 32-bit word, low lane first. `+`, `-` and `-x` wrap inside each lane. A comparison gives a lane
    mask of the same type: all ones in a true lane, zero in a false one. `pack(...)` builds one, `unpack(x)` reads it.
    """

    def __add__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __sub__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __lt__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __le__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __gt__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __ge__(self, other: Self) -> Self:
        return host_arithmetic(self)


class i8x4(Packed):
    """Four signed 8-bit lanes."""


class u8x4(Packed):
    """Four unsigned 8-bit lanes."""


class i16x2(Packed):
    """Two signed 16-bit lanes."""


class u16x2(Packed):
    """Two unsigned 16-bit lanes."""
