"""The operation forms. `@Unary` and `@Binary` wrap an operation's function in a concrete class whose `__call__` is
overloaded for each operand shape, so the operation states its signature once and both checkers read every call form.
The registry and capture see the function a form wraps (`compiler.source.plain`), so an operation's identity is that
function, and no table, row or host call changes."""

from collections.abc import Callable, Mapping
from types import FunctionType, UnionType
from typing import TYPE_CHECKING, overload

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

type Operand = ℝ | Tile[ℝ] | Tensor[ℝ]
# the operands a function of the reals converts, by the float it computes them in and gives back: an integer in
# the float of its width, a fraction in the float of the width of its parts and f32 at least
# the type a call computes in by its `via` keyword: a float, or a complex type for a complex operand
type Via = type[FloatingPoint] | type[cfp]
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

        `@exp.on` over `def _(x: T.f16 | T.bf16): ...` gives `exp` that body for the 2 half types, on every target that
        has no form of its own for them. `@exp.on(CPU)` gives it to the CPUs alone, ahead of a body written for every
        target, `@exp.on(NV[80])` to sm_80 and newer, and `@exp.on(Apple[9] | NV[89])` to either. `scalar=True` gives
        it to scalar operands alone, where its kernel does what a tile cannot yet, and a tile keeps the other rows.
        `method="approx"` gives it to the approximate version of an operation that has versions (`Versioned`); a body
        with no method is of the precise one."""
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
    or a Tensor of one, gives a value of the same type. Its table holds a row over the parts for a complex operand.

    A call may name its route, as constants read when the kernel is captured: `via=T.f64` computes in that float
    type, or `via=T.c128` in that complex type for a complex operand, and converts the result back, and
    `approx=True` takes the approximate form of the target where the function
    has one (what `krn.fast.math` names)."""

    @overload
    def __call__[X: ℂ](self, x: X, *, approx: bool = False, via: Via | None = None) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](self, x: Tile[X, D], *, approx: bool = False, via: Via | None = None) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self, x: Tensor[X, D], *, approx: bool = False, via: Via | None = None
    ) -> Tensor[X, D]: ...

    def __call__(self, x: Field, *, approx: bool = False, via: Via | None = None) -> Field:
        return self.function(x)


class _Versions(Form):
    """An operation with up to 3 versions that `method=` picks.

    `"approx"` is the fastest the device has for the type of the operand, and `"precise"` the most exact. A call
    that names none, `method=None`, takes the fastest, and that is all a type with one version needs, as a
    float of 8 bits or fewer that reads a table. A call names one version and nothing else, so no pair of
    keywords needs a meaning. The method is a constant, read when the kernel is captured. A type or a device
    with no path for a version it is asked for by name is not implemented (`MethodNotImplemented`), as a
    native tanh of an integer; the precise version exists for every type the function takes. `"native"` is
    the device's own function alone, a printed name or an instruction."""

    def __init__(self, function: FunctionType) -> None:
        super().__init__(function)
        operation.versions(function, "approx")

    def bound(self, target: Target, dtype: type[Scalar], method: Method = "approx") -> float | None:
        """The largest error the version `method` states on `target` for `dtype`, in units of the type."""
        return operation.stated(self.function, target, as_dtype(dtype), method)

    def within(
        self, dtype: type[Scalar], *, approx: Mapping[type[Target], float], precise: Mapping[type[Target], float]
    ) -> None:
        """State the largest error of each version for `dtype`, by family of devices, in units of the type.

        It is said once, beside the function, and the tests and the documentation read it from there. An
        approximate version is within 2**-11 of the value on every device, so a bound past that is refused."""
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
    def __call__[X: ℂ](
        self, x: X, rounding: Rounding = NEAREST, *, approx: bool = False, via: Via | None = None
    ) -> X: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self,
        x: Tile[X, D],
        rounding: Rounding = NEAREST,
        *,
        approx: bool = False,
        via: Via | None = None,
    ) -> Tile[X, D]: ...

    @overload
    def __call__[X: ℂ, D: Rank](
        self,
        x: Tensor[X, D],
        rounding: Rounding = NEAREST,
        *,
        approx: bool = False,
        via: Via | None = None,
    ) -> Tensor[X, D]: ...

    def __call__(
        self, x: Field, rounding: Rounding = NEAREST, *, approx: bool = False, via: Via | None = None
    ) -> Field:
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
    others is of its kind, a scalar of its type or a literal. `rounding` is a constant of `krn.types`.

    More operands come in pairs, a multiplier and a term, and each pair is one more fused step on the result so
    far, in the order written: `fma(a, b, c, d, e)` is `fma(fma(a, b, c), d, e)`."""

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
        *more: Scalar | float | Rounding,  # a mode after 3 operands, or pairs of a multiplier and a term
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
