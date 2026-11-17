"""Fractions of two integers: `rat[I]`, the rational numbers a device holds exactly, and its named widths."""

import numbers
from typing import Self, get_args

from .integer import i8, i16, i32, i64, sint
from .scalar import Ordered, host_arithmetic


class rat[I: sint](Ordered):
    """A fraction of two signed integers of one type.

    It holds a numerator and a denominator above zero that share no factor, so two equal fractions hold the same bits
    and zero is 0/1. Its operators are exact until a part leaves the type, where it wraps as an integer does. A
    fraction is built and computed inside a kernel; a host array of it is a record of the two parts. It is one of
    the reals of `krn.types`, so a function about the reals takes it, and computes on it where its table has a
    row for fractions or its body is arithmetic and comparisons alone."""

    num: I
    den: I

    @property
    def short_name(self) -> str:
        width = get_args(get_args(get_args(self.dtype)[0])[0])[0]
        return f"q{2 * width}"

    def __init__(self, num: I | int, den: I | int = 1) -> None:
        """`num / den` in lowest terms; a host box refuses construction and names the type."""
        raise TypeError("T.rat values are built inside a kernel: write the fraction there, not on the host")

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


numbers.Rational.register(rat)

q16 = rat[i8]
q32 = rat[i16]
q64 = rat[i32]
q128 = rat[i64]
