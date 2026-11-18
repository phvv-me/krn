"""The operation forms. `@Unary` and `@Binary` wrap an operation's function in a concrete class whose `__call__` is
overloaded for each operand shape, so the operation states its signature once and both checkers read every call form.
The registry and capture see the function a form wraps (`compiler.source.plain`), so an operation's identity is that
function, and no table, row or host call changes."""

from types import FunctionType
from typing import TYPE_CHECKING, overload

from ..types.rounding import Rounding

if TYPE_CHECKING:
    from krn.frontend.tensor import Tensor
    from krn.frontend.tile import Rank, Tile

    from ..types import ℂ, ℝ, i32, u1
    from ..types.classes import Class
    from ..types.numbers.floating import FloatingPoint, cfp, fp
    from ..types.numbers.scalar import Scalar

NEAREST = Rounding.NEAREST

type Operand = ℝ | Tile[ℝ] | Tensor[ℝ]
type Field = ℂ | Tile[ℂ] | Tensor[ℂ]


class Form:
    """An operation's function under a typed call. `function` is the identity the registry keys its table by."""

    def __init__(self, function: FunctionType) -> None:
        self.function = function
        self.__doc__ = function.__doc__
        self.__module__ = function.__module__
        self.__name__ = function.__name__
        self.__qualname__ = function.__qualname__
        self.__wrapped__ = function


def underlying[T](value: T) -> FunctionType | None:
    """The function an operation is: the one a Form wraps, a plain function as it is, and None for any other value."""
    if isinstance(value, Form):
        return value.function
    return value if isinstance(value, FunctionType) else None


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


class Analytic(Form):
    """An operation of one operand that is closed over the complex numbers too: a real or a complex scalar, or a Tile
    or a Tensor of one, gives a value of the same type. Its table holds a row over the parts for a complex operand."""

    @overload
    def __call__[X: ℂ](self, x: X) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D]) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D]) -> Tensor[X, D]: ...

    def __call__(self, x: Field) -> Field:
        return self.function(x)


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
    """An operation of one operand with two results of its type, as `modf` and `sincos` have.

    The operand is real or complex; a function with no row for a complex one refuses it by name."""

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


class Power(Form):
    """x to the power y: a float base with a float or a literal exponent, in every pairing of scalar, Tile and Tensor
    that broadcasts, and a complex base with a complex or a literal exponent."""

    @overload
    def __call__[F: fp](self, x: F, y: F | float) -> F: ...

    @overload
    def __call__[C: cfp](self, x: C, y: C | complex) -> C: ...

    @overload
    def __call__[F: fp, D: Rank](self, x: Tile[F, D], y: Tile[F, D] | F | float) -> Tile[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank](self, x: Tensor[F, D], y: Tensor[F, D] | F | float) -> Tensor[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank](self, x: F, y: Tile[F, D]) -> Tile[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank](self, x: F, y: Tensor[F, D]) -> Tensor[F, D]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](self, x: Tile[F, D], y: Tile[F, U]) -> Tile[F]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](self, x: Tensor[F, D], y: Tensor[F, U]) -> Tensor[F]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](self, x: Tile[F, D], y: Tile[F, U] | Tensor[F, U] | F | float) -> Tile[F]: ...

    @overload
    def __call__[F: fp, D: Rank, U: Rank](
        self, x: Tensor[F, D], y: Tile[F, U] | Tensor[F, U] | F | float
    ) -> Tensor[F]: ...

    def __call__(self, x: ℂ | Tile | Tensor, y: ℂ | Tile | Tensor | complex) -> ℂ | Tile | Tensor:
        return self.function(x, y)


class Quotient(Form):
    """An operation of two operands that is closed over the complex numbers too.

    Two values of one real or complex type, or a value and a literal, give a value of that type, and a Tile or a
    Tensor first takes its own kind, a scalar or a literal second. Its table holds a row over the parts for complex
    operands."""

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
    a Tile or a Tensor second, and a Tile or a Tensor first takes its own kind, a scalar or a literal second."""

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

    def __call__(self, x: Operand | float, y: Operand | float) -> Operand:
        return self.function(x, y)


class Classified(Form):
    """The test of the classes of one operand: a u1 for a scalar, and a u1 Tile or Tensor of the operand's shape.

    `classes` is a constant of `krn.types`, read when the kernel is captured: `is_(x, T.nan | T.inf)`."""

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


class Rounded(Form):
    """An operation of one operand, closed over the complex numbers, whose result goes to the side `rounding` names.

    `rounding` is a constant of `krn.types`, read when the kernel is captured: `sqrt(x, T.rd)`. The default, `T.rn`,
    is the operation as IEEE 754 defines it."""

    @overload
    def __call__[X: ℂ](self, x: X, rounding: Rounding = NEAREST) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D], rounding: Rounding = NEAREST) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tensor[X, D], rounding: Rounding = NEAREST) -> Tensor[X, D]: ...

    def __call__(self, x: Field, rounding: Rounding = NEAREST) -> Field:
        return self.function(x)


class RoundedQuotient(Form):
    """An operation of two operands, closed over the complex numbers, whose result goes to the side `rounding` names.

    Two values of one type, or a value and a literal, give a value of that type, and a Tile or a Tensor first takes
    its own kind, a scalar or a literal second. `rounding` is a constant of `krn.types`: `add(a, b, T.rd)`."""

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
        rounding: Rounding = NEAREST,
    ) -> Scalar | Tile | Tensor:
        return self.function(a, b, c)


class Wholed(Form):
    """An operation of one scalar, Tile or Tensor that makes its value whole, on the side `rounding` names.

    `rounding` is a constant of `krn.types`: `round(x, T.rd)`. The default `T.rn` rounds half to even, as Python."""

    @overload
    def __call__[T: Scalar](self, x: T, rounding: Rounding = NEAREST) -> T: ...

    @overload
    def __call__[T: Scalar, D: Rank](self, x: Tile[T, D], rounding: Rounding = NEAREST) -> Tile[T, D]: ...

    @overload
    def __call__[T: Scalar, D: Rank](self, x: Tensor[T, D], rounding: Rounding = NEAREST) -> Tensor[T, D]: ...

    def __call__(self, x: Scalar | Tile | Tensor, rounding: Rounding = NEAREST) -> Scalar | Tile | Tensor:
        return self.function(x)
