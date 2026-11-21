"""Fractions of two integers: `frac[I, U]`, the rational numbers a device holds exactly, and its named widths."""

import numbers
from typing import TYPE_CHECKING, ClassVar, Self, get_args

from .integer import i8, i16, i32, i64, sint, u8, u16, u32, u64, uint
from .scalar import Ordered, host_arithmetic

if TYPE_CHECKING:
    from .floating import fp as float_type


class frac[I: sint, U: uint](Ordered):
    """A fraction of a signed numerator over an unsigned denominator of the same width (owner, 2026-11-20).

    The denominator is above zero and shares no factor with the numerator, so two equal fractions hold the same
    bits and zero is 0/1. An unsigned denominator holds twice the range of a signed one in the same bits. Its
    operators are exact until a part leaves its type, where they raise OverflowError. A fraction is built and
    computed inside a kernel; a host array of it is a record of the two parts. It is one of the reals of
    `krn.types`, so a function about the reals takes it, and computes on it where its table has a row for fractions
    or its body is arithmetic and comparisons alone."""

    # No runtime value: the float a function of the fraction computes in (f32, or f64 for parts over 16 bits),
    # which a kernel reads at capture: `x.dtype.fp`.
    fp: ClassVar[type[float_type]]
    num: I
    den: U

    @property
    def short_name(self) -> str:
        width = get_args(get_args(get_args(self.dtype)[0])[0])[0]
        return f"q{2 * width}"

    def __init__(self, num: I | int, den: I | U | int = 1) -> None:
        """`num / den` in lowest terms; a denominator written as a signed integer gives its sign to the numerator.
        A host box refuses construction and names the type."""
        raise TypeError("T.frac values are built inside a kernel: write the fraction there, not on the host")

    def __add__(self, other: Self | I | int) -> Self:
        """A sum with a fraction of the same type, an integer of the type of the parts or a Python integer, which are
        fractions over one. The other operators take the same operands."""
        return host_arithmetic(self)

    def __radd__(self, other: I | int) -> Self:
        return host_arithmetic(self)

    def __sub__(self, other: Self | I | int) -> Self:
        return host_arithmetic(self)

    def __rsub__(self, other: I | int) -> Self:
        return host_arithmetic(self)

    def __mul__(self, other: Self | I | int) -> Self:
        return host_arithmetic(self)

    def __rmul__(self, other: I | int) -> Self:
        return host_arithmetic(self)

    def __truediv__(self, other: Self | I | int) -> Self:
        """The quotient; a zero divisor is an integer division by zero."""
        return host_arithmetic(self)

    def __rtruediv__(self, other: I | int) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __abs__(self) -> Self:
        return host_arithmetic(self)

    def __lt__(self, other: Self | I | float) -> bool:
        """An order with a fraction of the same type or an integer. The reals compare with a Python float, so the
        signature admits one, and the kernel compiler refuses a float beside a fraction by name."""
        return host_arithmetic(self)

    def __le__(self, other: Self | I | float) -> bool:
        return host_arithmetic(self)

    def __gt__(self, other: Self | I | float) -> bool:
        return host_arithmetic(self)

    def __ge__(self, other: Self | I | float) -> bool:
        return host_arithmetic(self)


numbers.Rational.register(frac)

q16 = frac[i8, u8]
q32 = frac[i16, u16]
q64 = frac[i32, u32]
q128 = frac[i64, u64]
