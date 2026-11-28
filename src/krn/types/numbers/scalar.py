import sys
from abc import ABC
from typing import TYPE_CHECKING, Literal, NoReturn, Self, overload

from ...frontend.declarations import intercepted_by_capture
from ..classes import Class
from ..rounding import Rounding

if TYPE_CHECKING:
    from .floating import FloatingPoint, Selector

L = Literal


def planned(feature: str) -> NoReturn:
    """A placeholder export refuses on the host and names the roadmap feature that will build it."""
    qualname = sys._getframe(1).f_code.co_qualname
    raise NotImplementedError(f"{qualname} cannot run on the host: it is planned in {feature} and not in this release")


def host_arithmetic(value: Scalar) -> NoReturn:
    """Operators of a device type compute inside a kernel; a host box refuses them and names its type."""
    raise TypeError(f"T.{value.short_name} values compute inside a kernel; use int(x) or float(x) for host arithmetic")


class Scalar:
    """Base of every device scalar, used as the bound of dtype parameters."""

    value: int | float
    __orig_class__: type[Self]

    def __init__(self, value: Scalar | int | float) -> None:
        self.value = value.value if isinstance(value, Scalar) else value

    def __eq__(self, other: object) -> bool:
        """Two boxes are equal when their types and values are; a box equals a Python number of its value. The `object`
        annotation is the Liskov contract of `__eq__`: the checkers reject a narrower parameter."""
        if isinstance(other, Scalar):
            return self.dtype == other.dtype and self.value == other.value
        return self.value == other

    def __hash__(self) -> int:
        return hash(self.value)

    def __repr__(self) -> str:
        """Its type and value, `f32(1.5)`: two equal boxes print alike, which a launch's memo keys a struct by, and the
        value's own text keeps -0.0 apart from 0.0."""
        return f"{self.short_name}({self.value!r})"

    def __int__(self) -> int:
        return int(self.value)

    def __float__(self) -> float:
        return float(self.value)

    @property
    def dtype(self) -> type[Self]:
        """The alias this box was built from (`T.u8`); a non-generic word type (`T.i8x4`) is its own class."""
        return getattr(self, "__orig_class__", type(self))

    @property
    def short_name(self) -> str:
        """The short name `T` gives this type, as messages spell it: `u8`, `f16`, `i8x4`."""
        return type(self).__name__

    def is_(self, classes: Class) -> bool:
        """Whether this value is in one of the IEEE 754 classes `classes` names: `x.is_(T.nan | T.inf)`."""
        intercepted_by_capture("Scalar.is_")

    def view[U: Scalar](self, dtype: type[U]) -> U:
        """The bits of this value read as `dtype`, of the same width: `bitcast(x, dtype)`."""
        intercepted_by_capture("Scalar.view")

    @overload
    def to[U: Scalar](self, dtype: type[U], rounding: Rounding | None = None, *, exact: bool = False) -> U: ...
    @overload
    def to(self, dtype: Selector, rounding: Rounding | None = None) -> FloatingPoint: ...
    def to[U: Scalar](
        self, dtype: type[U] | Selector, rounding: Rounding | None = None, *, exact: bool = False
    ) -> U | FloatingPoint:
        """Convert explicitly; a selector resolves when the kernel is captured."""
        intercepted_by_capture("Scalar.to")


class Ordered(Scalar, ABC):
    """Scalars with a total order: integers and floats, the reals of `krn.types`. Packed words compare per lane and are
    not Ordered."""

    def __add__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __sub__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __mul__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __lt__(self, other: Self | float) -> bool:
        return host_arithmetic(self)

    def __le__(self, other: Self | float) -> bool:
        return host_arithmetic(self)

    def __gt__(self, other: Self | float) -> bool:
        return host_arithmetic(self)

    def __ge__(self, other: Self | float) -> bool:
        return host_arithmetic(self)

    def __pos__(self) -> Self:
        return host_arithmetic(self)

    def __trunc__(self) -> int:
        return host_arithmetic(self)

    def __floor__(self) -> int:
        return host_arithmetic(self)

    def __ceil__(self) -> int:
        return host_arithmetic(self)

    @overload
    def __round__(self, ndigits: None = None) -> int: ...
    @overload
    def __round__(self, ndigits: int) -> Self: ...
    def __round__(self, ndigits: int | None = None) -> int | Self:
        return host_arithmetic(self)
