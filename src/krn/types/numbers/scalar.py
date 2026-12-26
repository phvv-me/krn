from abc import ABC
from typing import TYPE_CHECKING, Literal, NoReturn, Self, overload

from ...frontend.declarations import intercepted_by_capture
from ..classes import Class
from ..rounding import Rounding

if TYPE_CHECKING:
    pass

L = Literal


def host_arithmetic(value: Scalar) -> NoReturn:
    """Operators of a device type compute inside a kernel; a host box refuses them and names its type."""
    raise TypeError(f"T.{value.short_name} values compute inside a kernel; use int(x) or float(x) for host arithmetic")


class Scalar:
    """Base of every device scalar, used as the bound of dtype parameters."""

    value: int | float
    __orig_class__: type[Self]

    def __init__(self, value: Scalar | int | float) -> None:
        self.value = value.value if isinstance(value, Scalar) else value

    def __eq__[V](self, other: V) -> bool:
        """Two boxes are equal when their types and values are; a box equals a Python number of its value."""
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

    def to[U: Scalar](self, dtype: type[U], rounding: Rounding | None = None, *, exact: bool = False) -> U:
        """Convert explicitly."""
        intercepted_by_capture("Scalar.to")


class Ordered(Scalar, ABC):
    """Scalars with a total order: integers and floats, the reals of `krn.types`. Packed words compare per lane and are
    not Ordered."""

    def __add__(self, other: Self) -> Self:
        return host_arithmetic(self)

    def __neg__(self) -> Self:
        return host_arithmetic(self)

    def __lt__(self, other: Ordered | float) -> bool:
        return host_arithmetic(self)

    def __trunc__(self) -> int:
        return host_arithmetic(self)

    @overload
    def __round__(self, ndigits: None = None) -> int: ...
    @overload
    def __round__(self, ndigits: int) -> Self: ...
    def __round__(self, ndigits: int | None = None) -> int | Self:
        return host_arithmetic(self)

    __sub__ = __mul__ = __add__

    __pos__ = __neg__

    __le__ = __gt__ = __ge__ = __lt__

    __floor__ = __ceil__ = __trunc__
