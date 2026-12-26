from collections.abc import Callable
from typing import TYPE_CHECKING, overload
from typing import Literal as L

from .._internals.dataclass import node
from ..types.method import Method
from ..types.numbers.floating import FloatingPoint, cfp, f32, f64, fp
from ..types.numbers.integer import Integer, i32, u1
from ..types.numbers.scalar import Scalar
from ..types.rounding import Rounding
from .declarations import intercepted_by_capture
from .fluent import Fluent

if TYPE_CHECKING:
    from .tensor import Tensor

type Rank = L[0, 1, 2, 3, 4, 5, 6, 7, 8]
type _Element = type[Scalar] | None


class Tile[E: Scalar, R: Rank = Rank](Fluent[E]):
    """A block-cooperative value. Element access exists only through the operations below."""

    shape: tuple[int, ...]

    dtype: type[E]

    @property
    def argmax(self) -> ArgExtremum[E, R]:
        """Index of the first largest element over an axis: the first NaN when one exists, else the lowest index of the
        largest value."""
        return ArgExtremum(self)

    @property
    def argmin(self) -> ArgExtremum[E, R]:
        """Index of the first smallest element over an axis: the first NaN when one exists, else the lowest index of the
        smallest value."""
        return ArgExtremum(self)

    @property
    def imag[F: FloatingPoint](self: Tile[cfp[F], R]) -> Tile[F, R]:
        """The imaginary part of each element of a complex tile."""
        intercepted_by_capture("Tile.imag")

    @property
    def logsumexp(self) -> ArithmeticReduction[E, R]:
        """log(sum(e^x)) over an axis, for float tiles only: an integer tile is refused. The result is the tile's
        type."""
        return ArithmeticReduction(self)

    @property
    def max(self) -> Extremum[E, R]:
        """Largest over an axis."""
        return Extremum(self)

    @property
    def mean(self) -> ArithmeticReduction[E, R]:
        """mean of the valid lanes over an axis, for float tiles only: an integer tile is refused. A proven-empty axis
        raises, a lane with none is NaN and is stored. The result is the tile's type."""
        return ArithmeticReduction(self)

    @property
    def min(self) -> Extremum[E, R]:
        """Smallest over an axis."""
        return Extremum(self)

    @property
    def pad(self) -> Padding[E, R]:
        """`x.pad[before, after](fill)`: each axis grows by `before` and `after` lanes, and the lanes the operand does
        not hold take `fill`, so the padded tile has no invalid lane."""
        intercepted_by_capture("Tile.pad")

    @property
    def prod(self) -> ArithmeticReduction[E, R]:
        """product over an axis, accumulated and typed as `sum`."""
        return ArithmeticReduction(self)

    @property
    def real[F: FloatingPoint](self: Tile[cfp[F], R]) -> Tile[F, R]:
        """The real part of each element of a complex tile, a float of the type of the parts."""
        intercepted_by_capture("Tile.real")

    @property
    def sum(self) -> ArithmeticReduction[E, R]:
        """sum over an axis. The result is the tile's type, or i32 for flags, which it counts. Floats of at most 32
        bits accumulate in f32, a float64 in f64 and integers in their own type. `Acc=` and `D=` change the accumulator
        and the result independently."""
        return ArithmeticReduction(self)

    @overload
    def __add__[Q: Rank](self: Tile[u1, Q], other: Tile[u1, Q]) -> Tile[i32, Q]: ...

    @overload
    def __add__(self, other: E | float) -> Tile[E, R]: ...

    @overload
    def __add__(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[E, L[2]]: ...

    @overload
    def __add__(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[E, L[2]]: ...

    @overload
    def __add__[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[E, Q]: ...

    @overload
    def __add__[D: Rank](self, other: Tile[E, D] | Tensor[E, D] | Tile[u1, D] | Tensor[u1, D]) -> Tile[E]: ...

    def __add__[T: Scalar, D: Rank](
        self, other: Tile[E, D] | Tensor[E, D] | Tile[u1, D] | Tensor[u1, D] | E | float
    ) -> Tile[T, Rank]:
        intercepted_by_capture("an operator of Tile")

    @overload
    def __sub__(self, other: E | float) -> Tile[E, R]: ...

    @overload
    def __sub__(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[E, L[2]]: ...

    @overload
    def __sub__(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[E, L[2]]: ...

    @overload
    def __sub__[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[E, Q]: ...

    @overload
    def __sub__[D: Rank](self, other: Tile[E, D] | Tensor[E, D] | Tile[u1, D] | Tensor[u1, D]) -> Tile[E]: ...

    def __sub__[T: Scalar, D: Rank](
        self, other: Tile[E, D] | Tensor[E, D] | Tile[u1, D] | Tensor[u1, D] | E | float
    ) -> Tile[T, Rank]:
        intercepted_by_capture("an operator of Tile")

    @overload
    def __lt__(self, other: E | float) -> Tile[u1, R]: ...

    @overload
    def __lt__(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[u1, L[2]]: ...

    @overload
    def __lt__(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[u1, L[2]]: ...

    @overload
    def __lt__[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[u1, Q]: ...

    @overload
    def __lt__[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[u1]: ...

    def __lt__[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        intercepted_by_capture("a comparison of Tile")

    @overload
    def __matmul__(self: Tile[f64, L[2]], other: Tile[f64, L[2]]) -> Tile[f64, L[2]]: ...

    @overload
    def __matmul__[I: Integer, J: Integer](self: Tile[I, L[2]], other: Tile[J, L[2]]) -> Tile[i32, L[2]]: ...

    @overload
    def __matmul__[P: FloatingPoint, Q: FloatingPoint](self: Tile[P], other: Tile[Q]) -> Tile[f32, L[2]]: ...

    def __matmul__[Q: Scalar](self, other: Tile[Q]) -> Tile:
        """Product with the default accumulator: float32 for fp8, f16, bf16 and f32, and float64 for f64."""
        intercepted_by_capture("Tile.__matmul__")

    def __iadd__[F: FloatingPoint](self, other: Tile[E] | Tile[F] | E | float) -> Tile[E, R]:
        """`acc += value`, a narrower float widened to the accumulator first (CONTRIBUTING rule 52)."""
        intercepted_by_capture("Tile.__iadd__")

    def __neg__(self) -> Tile[E, R]:
        intercepted_by_capture("an operator of Tile")

    @overload
    def __pow__[F: fp, Q: Rank](self: Tile[F, Q], other: Tile[F, Q] | F | float) -> Tile[F, Q]: ...

    @overload
    def __pow__[F: fp, D: Rank](self: Tile[F, R], other: Tile[F, D] | Tensor[F, D]) -> Tile[F]: ...

    def __pow__[F: fp, D: Rank, U: Rank](
        self: Tile[F, D], other: Tile[F, U] | Tensor[F, U] | F | float
    ) -> Tile[F, Rank]:
        intercepted_by_capture("an operator of Tile")

    def __radd__(self, other: E | float) -> Tile[E, R]:
        intercepted_by_capture("an operator of Tile")

    def _integer_operator[I: Integer, Q: Rank](self: Tile[I, Q], other: Tile[I, Q] | I | int) -> Tile[I, Q]:
        """An integer operator, elementwise in the tile's type; a shift keeps the type of its left operand."""
        intercepted_by_capture("an integer operator of Tile")

    def __invert__[I: Integer, Q: Rank](self: Tile[I, Q]) -> Tile[I, Q]:
        intercepted_by_capture("an integer operator of Tile")

    __abs__ = __neg__

    __mul__ = __truediv__ = __sub__

    __le__ = __gt__ = __ge__ = __lt__

    __rmul__ = __rsub__ = __rtruediv__ = __radd__

    __and__ = __or__ = __xor__ = __lshift__ = __rshift__ = __mod__ = __floordiv__ = _integer_operator

    __rand__ = __ror__ = __rxor__ = __rlshift__ = __rmod__ = __rfloordiv__ = _integer_operator

    @overload
    def cumsum(self: Tile[u1, R], axis: int = -1, *, exclusive: bool = False) -> Tile[i32, R]: ...

    @overload
    def cumsum(self: Tile[E, R], axis: int = -1, *, exclusive: bool = False) -> Tile[E, R]: ...

    def cumsum[A: Scalar, B: Scalar](self: Tile[A, R], axis: int = -1, *, exclusive: bool = False) -> Tile[B, R]:
        """The running sum along `axis` of a row or a matrix. `exclusive=True` starts each line at zero."""
        intercepted_by_capture("Tile.cumsum")

    def log_softmax(self, axis: int = -1, *, method: Method | None = None) -> Tile[E, R]:
        """log(softmax(x)) over an axis, computed stably, in the version `method` names, as `math.log_softmax`."""
        intercepted_by_capture("Tile.log_softmax")

    def mma[Q: Scalar](
        self: Tile[E, L[2]],
        other: Tile[Q, L[2]],
        acc: Tile[f32, L[2]],
        *,
        promote_every: int | None = None,
    ) -> Tile[f32, L[2]]:
        """Matrix multiply-accumulate into a float32 accumulator: acc + self @ other, in a fresh tile."""
        intercepted_by_capture("Tile.mma")

    def scaled[S: Scalar](self: Tile[E, L[2]], scales: Tile[S, L[2]]) -> Tile[E, L[2]]:
        """The tile of fp8, fp6 or fp4 codes with a scale for each run of its columns.
        There is one row of scales for each row of codes: element (i, j) is `self[i, j] * abs(scales[i, j // run])`,
        where `run` is the columns of `self` over the columns of `scales`. A scale is an e8m0, a power of two (the MX
        formats, a run of 32), or an e4m3 read as its magnitude, since a matrix unit takes scales without a sign
        (NVFP4, e2m1 codes and a run of 16). It is the operand of a block-scaled product,
        `acc += a.scaled(sa) @ w.scaled(sw).transpose()`, which a matrix unit with block scaling multiplies as it
        stands; a target without one, or with none for that scale type and run, refuses it by name."""
        intercepted_by_capture("Tile.scaled")

    def softmax(self, axis: int = -1, *, method: Method | None = None) -> Tile[E, R]:
        """e^x / sum(e^x) over an axis, computed stably, in the version `method` names, as `math.softmax`."""
        intercepted_by_capture("Tile.softmax")

    def to[U: Scalar](self, dtype: type[U], rounding: Rounding | None = None) -> Tile[U, R]:
        """Convert every element."""
        intercepted_by_capture("Tile.to")

    def transpose(self: Tile[E, L[2]]) -> Tile[E, L[2]]:
        """The transpose of a matrix tile: element (i, j) of the result is element (j, i) of the operand."""
        intercepted_by_capture("Tile.transpose")


class Padding[E: Scalar, R: Rank = Rank]:
    """The `pad` step of a tile: subscripted with the lanes added before and after each axis, then called with the fill.
    The padded tile keeps the rank of its operand, with runtime extents."""

    def __getitem__(self, lanes: tuple[int, ...]) -> Callable[[E | float], Tile[E, R]]:
        intercepted_by_capture("Padding.__getitem__")


@node
class ArithmeticReduction[E: Scalar, R: Rank = Rank]:
    """The object `sum`, `prod`, `mean` and `logsumexp` return, called with the axis: `Acc=` names the accumulator and
    `D=` the type of the result."""

    tile: Tile[E]

    @overload
    def __call__(self: ArithmeticReduction[u1, R], axis: int = -1, *, keepdims: L[True]) -> Tile[i32, R]: ...

    @overload
    def __call__(self: ArithmeticReduction[u1, L[1]], axis: int = -1, *, keepdims: L[False] = False) -> i32: ...

    @overload
    def __call__(self: ArithmeticReduction[u1, R], axis: int = -1, *, keepdims: bool = False) -> Tile[i32]: ...

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[True], Acc: _Element = None) -> Tile[E, R]: ...

    @overload
    def __call__(
        self: ArithmeticReduction[E, L[1]],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: _Element = None,
    ) -> E: ...

    @overload
    def __call__(
        self: ArithmeticReduction[E, L[2]],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: _Element = None,
    ) -> Tile[E, L[1]]: ...

    @overload
    def __call__(self, axis: int = -1, *, keepdims: bool = False, Acc: _Element = None) -> Tile[E]: ...

    @overload
    def __call__[D: Scalar](
        self, axis: int = -1, *, keepdims: L[True], Acc: _Element = None, D: type[D]
    ) -> Tile[D, R]: ...

    @overload
    def __call__[D: Scalar](
        self: ArithmeticReduction[E, L[1]],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: _Element = None,
        D: type[D],
    ) -> D: ...

    @overload
    def __call__[D: Scalar](
        self: ArithmeticReduction[E, L[2]],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: _Element = None,
        D: type[D],
    ) -> Tile[D, L[1]]: ...

    @overload
    def __call__[D: Scalar](
        self, axis: int = -1, *, keepdims: bool = False, Acc: _Element = None, D: type[D]
    ) -> Tile[D]: ...

    def __call__[T: Scalar](
        self,
        axis: int = -1,
        *,
        keepdims: bool = False,
        Acc: _Element = None,
        D: type[T] | None = None,
    ) -> Tile[T] | T:
        intercepted_by_capture("ArithmeticReduction.__call__")


@node
class Extremum[E: Scalar, R: Rank = Rank]:
    """The object `max` and `min` return, called with the axis."""

    tile: Tile[E]

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[True]) -> Tile[E, R]: ...

    @overload
    def __call__(self: Extremum[E, L[1]], axis: int = -1, *, keepdims: L[False] = False) -> E: ...

    @overload
    def __call__(self: Extremum[E, L[2]], axis: int = -1, *, keepdims: L[False] = False) -> Tile[E, L[1]]: ...

    @overload
    def __call__(self, axis: int = -1, *, keepdims: bool = False) -> Tile[E]: ...

    def __call__(self, axis: int = -1, *, keepdims: bool = False) -> Tile[E] | E:
        intercepted_by_capture("Extremum.__call__")


@node
class ArgExtremum[E: Scalar, R: Rank = Rank]:
    """The object `argmax` and `argmin` return, called with the axis, which yields the int32 index of each row."""

    tile: Tile[E]

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[True]) -> Tile[i32, R]: ...

    @overload
    def __call__(self: ArgExtremum[E, L[2]], axis: int = -1, *, keepdims: L[False] = False) -> Tile[i32, L[1]]: ...

    @overload
    def __call__(self, axis: int = -1, *, keepdims: bool = False) -> Tile[i32]: ...

    def __call__(self, axis: int = -1, *, keepdims: bool = False) -> Tile[i32]:
        intercepted_by_capture("ArgExtremum.__call__")
