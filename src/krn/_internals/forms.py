from collections.abc import Callable, Mapping
from types import FunctionType, MappingProxyType, UnionType
from typing import TYPE_CHECKING, ClassVar, overload

from ..compiler.dtypes import as_dtype
from ..facts.targets import Condition, Level, Vendor
from ..types.method import Method
from ..types.rounding import Rounding
from . import operation

if TYPE_CHECKING:
    from ..facts.targets import Target
    from ..frontend.tensor import Tensor
    from ..frontend.tile import Rank, Tile
    from ..types import ℂ, ℝ, i32, u1
    from ..types.classes import Class
    from ..types.numbers.floating import FloatingPoint, cfp, fp
    from ..types.numbers.scalar import Scalar

NEAREST = Rounding.NEAREST
UNSTATED: Mapping[type[Target], float] = MappingProxyType({})

type Field = ℂ | Tile[ℂ] | Tensor[ℂ]
type Operand = ℝ | Tile[ℝ] | Tensor[ℝ]


class Form:
    """An operation's function under a typed call. `function` is the identity the registry keys its table by."""

    def __init__(self, function: FunctionType) -> None:
        self.function = function
        self.__doc__ = function.__doc__
        self.__module__ = function.__module__
        self.__name__ = function.__name__
        self.__qualname__ = function.__qualname__
        self.__wrapped__ = function

    @overload
    def on[S](self, body: Callable[..., S], /) -> Callable[..., S]: ...

    @overload
    def on[S](
        self,
        condition: Level | Condition | UnionType | Vendor | None = None,
        /,
        *,
        scalar: bool = False,
        method: Method | None = None,
    ) -> Callable[[Callable[..., S]], Callable[..., S]]: ...

    def on[S](
        self,
        condition: Callable[..., S] | Level | Condition | UnionType | Vendor | None = None,
        /,
        *,
        scalar: bool = False,
        method: Method | None = None,
    ) -> Callable[..., S] | Callable[[Callable[..., S]], Callable[..., S]]:
        """Register a body as the form of this operation for the types its parameters are annotated with.

        condition: the targets it is for, every target when None.
        scalar: for scalar operands alone.
        method: the version it is, of an operation that has versions.
        """
        if not (condition is None or isinstance(condition, Level | Condition | UnionType | Vendor)):
            return self.on()(condition)
        rows = operation.alternatives(() if condition is None else (condition,))

        def register(body: Callable[..., S]) -> Callable[..., S]:
            for targets, minimum in rows:
                operation.overload(self.function, *targets, minimum=minimum, scalar=scalar, method=method)(body)
            return body

        return register


def underlying[T](value: T) -> FunctionType | None:
    """The function an operation is: the one a Form wraps, a plain function as it is, and None for any other value."""
    if isinstance(value, Form):
        return value.function
    return value if isinstance(value, FunctionType) else None


def passed_operation[T](value: T) -> FunctionType | None:
    """The operation a launch passes to a kernel, such as `math.softmax`, or None for another value."""
    function = underlying(value)
    return function if function is not None and operation.registered(function) else None


class Unary(Form):
    """A real operation of one operand: a scalar, or a Tile or a Tensor of the same type. The bound is the set the
    operation is about; its table says which types lower on a target and refuses the rest by name."""

    @overload
    def __call__[X: ℝ](self, x: X) -> X: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tile[X, D]) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tensor[X, D]) -> Tensor[X, D]: ...

    def __call__(self, x: Operand) -> Operand:
        return self.function(x)


class _Versions(Form):
    """An operation with up to 3 versions that `method=` picks. A call that names none takes `default`."""

    default: ClassVar[Method] = "approx"
    shared: ClassVar[bool] = False

    def __init__(self, function: FunctionType) -> None:
        super().__init__(function)
        operation.versions(function, self.default, shared=self.shared)

    def bound(self, target: Target, dtype: type[Scalar], method: Method | None = None) -> float | None:
        """The largest error a version states on `target` for `dtype`, in units, by default `default`'s."""
        return operation.stated(self.function, target, as_dtype(dtype), method or self.default)

    def within(
        self,
        dtype: type[Scalar],
        *,
        approx: Mapping[type[Target], float] = UNSTATED,
        precise: Mapping[type[Target], float] = UNSTATED,
    ) -> None:
        """State the largest error of each version for `dtype`, by family of devices, in units of the type."""
        operation.state(self.function, as_dtype(dtype), "approx", approx)
        operation.state(self.function, as_dtype(dtype), "precise", precise)


class Versioned(_Versions):
    """An operation of one operand, closed over the complex numbers, with versions that `method=` picks."""

    @overload
    def __call__[X: ℂ](self, x: X, *, method: Method | None = None) -> X: ...

    @overload
    def __call__(self, x: float, *, method: Method | None = None) -> float: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D], *, method: Method | None = None) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D], *, method: Method | None = None) -> Tensor[X, D]: ...

    def __call__(self, x: Field | float, *, method: Method | None = None) -> Field | float:
        return self.function(x)


class RealVersioned(_Versions):
    """A real operation of one operand with versions that `method=` picks, as `Versioned` is for one closed over the
    complex numbers (`erf`)."""

    @overload
    def __call__[X: ℝ](self, x: X, *, method: Method | None = None) -> X: ...

    @overload
    def __call__(self, x: float, *, method: Method | None = None) -> float: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tile[X, D], *, method: Method | None = None) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tensor[X, D], *, method: Method | None = None) -> Tensor[X, D]: ...

    def __call__(self, x: Operand | float, *, method: Method | None = None) -> Operand | float:
        return self.function(x)


class Normalized(_Versions):
    """An operation on each line of a tile along `axis`, as `softmax` is. One body serves every version: the functions
    it calls take the one that `method=` picks."""

    shared = True

    def __call__[E: fp, D: Rank](self, x: Tile[E, D], axis: int = -1, *, method: Method | None = None) -> Tile[E, D]:
        return self.function(x, axis)


class Periodic(Versioned):
    """A `Versioned` operation that is precise unless a call names the approximate version, which holds for a small
    operand alone (`sin`)."""

    default = "precise"


class Folded(Form):
    """An operation closed over the reals and the complex numbers that also folds a lone Python number, as `sign` and
    `conj` do."""

    @overload
    def __call__[X: ℂ](self, x: X) -> X: ...

    @overload
    def __call__(self, x: float) -> float: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D]) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D]) -> Tensor[X, D]: ...

    def __call__(self, x: Field | float) -> Field | float:
        return self.function(x)


class Modulus(Form):
    """The size of a number: a real operand gives its own type, and a complex one the float type of its parts."""

    @overload
    def __call__[X: ℝ](self, x: X) -> X: ...

    @overload
    def __call__(self, x: float) -> float: ...

    @overload
    def __call__[F: FloatingPoint](self, x: cfp[F]) -> F: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tile[X, D]) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tensor[X, D]) -> Tensor[X, D]: ...

    @overload
    def __call__[F: FloatingPoint, D: Rank](self, x: Tile[cfp[F], D]) -> Tile[F, D]: ...

    @overload
    def __call__[F: FloatingPoint, D: Rank](self, x: Tensor[cfp[F], D]) -> Tensor[F, D]: ...

    def __call__(self, x: ℂ | Tile | Tensor | float) -> ℝ | Tile | Tensor | float:
        return self.function(x)


class Predicate(Form):
    """A test of one operand, real or complex: a u1 for a scalar, and a u1 Tile or Tensor of the operand's shape."""

    @overload
    def __call__[X: ℂ](self, x: X) -> u1: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D]) -> Tile[u1, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D]) -> Tensor[u1, D]: ...

    def __call__(self, x: Field) -> u1 | Tile[u1] | Tensor[u1]:
        return self.function(x)


class Pair(Form):
    """An operation of one operand with two results of its type, as `modf` and `sincos` have."""

    @overload
    def __call__[X: ℂ](self, x: X) -> tuple[X, X]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D]) -> tuple[Tile[X, D], Tile[X, D]]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D]) -> tuple[Tensor[X, D], Tensor[X, D]]: ...

    def __call__(self, x: Field) -> tuple[Field, Field]:
        return self.function(x)


class Scaled(Form):
    """A real operation of one operand that gives a value of its type and an i32 exponent, as `frexp` does."""

    @overload
    def __call__[X: ℝ](self, x: X) -> tuple[X, i32]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tile[X, D]) -> tuple[Tile[X, D], Tile[i32, D]]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tensor[X, D]) -> tuple[Tensor[X, D], Tensor[i32, D]]: ...

    def __call__(self, x: Operand) -> tuple[Operand, i32 | Tile[i32] | Tensor[i32]]:
        return self.function(x)


class Power(_Versions):
    """x to the power y: a float base with a float or a literal exponent, in every pairing of scalar, Tile and Tensor
    that broadcasts, and a complex base with a complex or a literal exponent."""

    @overload
    def __call__[F: fp](self, x: F, y: F | float, *, method: Method | None = None) -> F: ...

    @overload
    def __call__[C: cfp](self, x: C, y: C | complex, *, method: Method | None = None) -> C: ...

    @overload
    def __call__[F: fp, D: Rank](
        self, x: Tile[F, D], y: Tile[F, D] | F | float, *, method: Method | None = None
    ) -> Tile[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank](
        self, x: Tensor[F, D], y: Tensor[F, D] | F | float, *, method: Method | None = None
    ) -> Tensor[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank](self, x: F, y: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank](self, x: F, y: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](
        self, x: Tile[F, D], y: Tile[F, U], *, method: Method | None = None
    ) -> Tile[F]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](
        self, x: Tensor[F, D], y: Tensor[F, U], *, method: Method | None = None
    ) -> Tensor[F]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](
        self, x: Tile[F, D], y: Tile[F, U] | Tensor[F, U] | F | float, *, method: Method | None = None
    ) -> Tile[F]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](
        self, x: Tensor[F, D], y: Tile[F, U] | Tensor[F, U] | F | float, *, method: Method | None = None
    ) -> Tensor[F]: ...

    def __call__(
        self, x: ℂ | Tile | Tensor, y: ℂ | Tile | Tensor | complex, *, method: Method | None = None
    ) -> ℂ | Tile | Tensor:
        return self.function(x, y)


class Quotient(Form):
    """An operation of two operands that is closed over the complex numbers too."""

    @overload
    def __call__[X: ℂ](self, x: X, y: X | complex) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D], y: Tile[X, D] | X | complex) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D], y: Tensor[X, D] | X | complex) -> Tensor[X, D]: ...

    def __call__(self, x: Field, y: Field | complex) -> Field:
        return self.function(x, y)


class Binary(Form):
    """A real operation of two operands. A scalar takes a scalar or a literal second, a literal first takes a scalar,
    a Tile or a Tensor second, and a Tile or a Tensor first takes its own kind, a scalar or a literal second. The
    last form is the kernel written once for a scalar and a tile, whose operands are `X | Tile[X]`."""

    @overload
    def __call__[X: ℝ](self, x: X, y: X | float) -> X: ...

    @overload
    def __call__[X: ℝ](self, x: float, y: X) -> X: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: float, y: Tile[X, D]) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: float, y: Tensor[X, D]) -> Tensor[X, D]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tile[X, D], y: Tile[X] | X | float) -> Tile[X]: ...

    @overload
    def __call__[X: ℝ, D: Rank](self, x: Tensor[X, D], y: Tensor[X] | X | float) -> Tensor[X]: ...

    @overload
    def __call__[X: ℝ](self, x: X | Tile[X], y: X | Tile[X] | float) -> X | Tile[X]: ...

    def __call__(self, x: Operand | float, y: Operand | float) -> Operand:
        return self.function(x, y)


class Classified(Form):
    """The test of the classes of one operand: a u1 for a scalar, and a u1 Tile or Tensor of the operand's shape."""

    @overload
    def __call__[X: Scalar](self, x: X, classes: Class) -> u1: ...

    @overload
    def __call__(self, x: float, classes: Class) -> u1: ...

    @overload
    def __call__[X: Scalar, D: Rank](self, x: Tile[X, D], classes: Class) -> Tile[u1, D]: ...

    @overload
    def __call__[X: Scalar, D: Rank](self, x: Tensor[X, D], classes: Class) -> Tensor[u1, D]: ...

    def __call__(self, x: Scalar | Tile | Tensor | float, classes: Class) -> u1 | Tile[u1] | Tensor[u1]:
        return self.function(x)


class Rounded(_Versions):
    """An operation of one operand, closed over the complex numbers, whose result goes to the side `rounding` names. It
    is correctly rounded unless a call names the approximate version."""

    default = "precise"

    @overload
    def __call__[X: ℂ](self, x: X, rounding: Rounding = NEAREST, *, method: Method | None = None) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self, x: Tile[X, D], rounding: Rounding = NEAREST, *, method: Method | None = None
    ) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self, x: Tensor[X, D], rounding: Rounding = NEAREST, *, method: Method | None = None
    ) -> Tensor[X, D]: ...

    def __call__(self, x: Field, rounding: Rounding = NEAREST, *, method: Method | None = None) -> Field:
        return self.function(x)


class VersionedQuotient(_Versions):
    """A `RoundedQuotient` with versions, which is correctly rounded unless a call names the approximate one (`div`)."""

    default = "precise"

    @overload
    def __call__[X: ℂ](
        self, x: X, y: X | complex, rounding: Rounding = NEAREST, *, method: Method | None = None
    ) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self, x: Tile[X, D], y: Tile[X, D] | X | complex, rounding: Rounding = NEAREST, *, method: Method | None = None
    ) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self,
        x: Tensor[X, D],
        y: Tensor[X, D] | X | complex,
        rounding: Rounding = NEAREST,
        *,
        method: Method | None = None,
    ) -> Tensor[X, D]: ...

    def __call__(
        self, x: Field, y: Field | complex, rounding: Rounding = NEAREST, *, method: Method | None = None
    ) -> Field:
        return self.function(x, y)


class RoundedQuotient(Form):
    """An operation of two operands, closed over the complex numbers, whose result goes to the side `rounding` names."""

    @overload
    def __call__[X: ℂ](self, x: X, y: X | complex, rounding: Rounding = NEAREST) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self, x: Tile[X, D], y: Tile[X, D] | X | complex, rounding: Rounding = NEAREST
    ) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self, x: Tensor[X, D], y: Tensor[X, D] | X | complex, rounding: Rounding = NEAREST
    ) -> Tensor[X, D]: ...

    def __call__(self, x: Field, y: Field | complex, rounding: Rounding = NEAREST) -> Field:
        return self.function(x, y)


class Fused(Form):
    """`a * b + c` with one rounding: the first operand gives the type, a scalar, a Tile or a Tensor, and each of the
    others is of its kind, a scalar of its type or a literal. `rounding` is a constant of `krn.types`."""

    @overload
    def __call__[T: Scalar](self, a: T, b: T | float, c: T | float, rounding: Rounding = NEAREST) -> T: ...

    @overload
    def __call__[T: Scalar](
        self,
        a: T,
        b: T | float,
        c: T | float,
        d: T | float,
        e: T | float,
        /,
        *more: T | float,
        rounding: Rounding = NEAREST,
    ) -> T: ...

    @overload
    def __call__[T: Scalar, D: Rank](
        self, a: Tile[T, D], b: Tile[T, D] | T | float, c: Tile[T, D] | T | float, rounding: Rounding = NEAREST
    ) -> Tile[T, D]: ...

    @overload
    def __call__[T: Scalar, D: Rank](
        self, a: Tensor[T, D], b: Tensor[T, D] | T | float, c: Tensor[T, D] | T | float, rounding: Rounding = NEAREST
    ) -> Tensor[T, D]: ...

    def __call__(
        self,
        a: Scalar | Tile | Tensor,
        b: Scalar | Tile | Tensor | float,
        c: Scalar | Tile | Tensor | float,
        *more: Scalar | float | Rounding,
        rounding: Rounding = NEAREST,
    ) -> Scalar | Tile | Tensor:
        return self.function(a, b, c)


class Wholed(Form):
    """An operation of one scalar, Tile or Tensor that makes its value whole, on the side `rounding` names."""

    @overload
    def __call__[T: Scalar](self, x: T, rounding: Rounding = NEAREST) -> T: ...

    @overload
    def __call__[T: Scalar, D: Rank](self, x: Tile[T, D], rounding: Rounding = NEAREST) -> Tile[T, D]: ...

    @overload
    def __call__[T: Scalar, D: Rank](self, x: Tensor[T, D], rounding: Rounding = NEAREST) -> Tensor[T, D]: ...

    def __call__(self, x: Scalar | Tile | Tensor, rounding: Rounding = NEAREST) -> Scalar | Tile | Tensor:
        return self.function(x)
