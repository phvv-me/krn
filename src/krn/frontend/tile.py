"""The tile: a block-cooperative value of a shape fixed at capture, in registers or shared memory.

Its operations fuse into the surrounding kernel; element access exists only through them. See `krn.frontend.memory`
for the tensor model and why the rank is a literal.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NoReturn, overload
from typing import Literal as L

from ..types.classes import Class
from ..types.method import Method
from ..types.numbers.floating import FloatingPoint, Selector, bf16, cfp, f8e4m3fn, f8e5m2, f16, f32, f64, fp
from ..types.numbers.integer import Integer, i32, u1
from ..types.numbers.scalar import Ordered, Scalar
from ..types.rounding import Rounding
from .declarations import intercepted_by_capture
from .ein import Elementwise


class HostMath:
    """The `math` that a method body names on the host. A body lowers only inside a kernel, where capture reads its call
    and never runs the body, so an operation called here refuses by its name."""

    def __getattr__(self, operation: str) -> Callable[..., NoReturn]:
        def refuse(*args, **kwargs) -> NoReturn:
            raise NotImplementedError(
                f"math.{operation} cannot run on the host: it lowers inside a kernel, "
                "so call it inside a @kernel function"
            )

        return refuse


if TYPE_CHECKING:
    from .. import math
    from .tensor import Tensor
else:
    math = HostMath()

type _Blocks = int | float | tuple[int | float, ...]
# The rank of a Tensor or a Tile. The class parameter R appears only in results and in `self`, never in an operand, so
# the checkers infer it covariant: a rank-two tile is a `Tile[E]`, the rank not known yet.
type Rank = L[0, 1, 2, 3, 4, 5, 6, 7, 8]


class Tile[E: Scalar, R: Rank = Rank]:
    """A block-cooperative value. Element access exists only through the operations below."""

    shape: tuple[int, ...]

    dtype: type[E]

    @overload
    def __ge__(self, other: E | float) -> Tile[u1, R]: ...

    @overload
    def __ge__(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[u1, L[2]]: ...

    @overload
    def __ge__(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[u1, L[2]]: ...

    @overload
    def __ge__[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[u1, Q]: ...

    @overload
    def __ge__[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[u1]: ...

    def __ge__[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X >= other, elementwise: a bool tile."""
        intercepted_by_capture("Tile.__ge__")

    @overload
    def __gt__(self, other: E | float) -> Tile[u1, R]: ...

    @overload
    def __gt__(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[u1, L[2]]: ...

    @overload
    def __gt__(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[u1, L[2]]: ...

    @overload
    def __gt__[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[u1, Q]: ...

    @overload
    def __gt__[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[u1]: ...

    def __gt__[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X > other, elementwise: a bool tile."""
        intercepted_by_capture("Tile.__gt__")

    def __invert__[I: Integer, Q: Rank](self: Tile[I, Q]) -> Tile[I, Q]:
        intercepted_by_capture("Tile.__invert__")

    @overload
    def __le__(self, other: E | float) -> Tile[u1, R]: ...

    @overload
    def __le__(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[u1, L[2]]: ...

    @overload
    def __le__(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[u1, L[2]]: ...

    @overload
    def __le__[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[u1, Q]: ...

    @overload
    def __le__[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[u1]: ...

    def __le__[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X <= other, elementwise: a bool tile."""
        intercepted_by_capture("Tile.__le__")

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
        """X < other, elementwise: a bool tile."""
        intercepted_by_capture("Tile.__lt__")

    @overload
    def __matmul__(self: Tile[f16, L[2]], other: Tile[f16, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[bf16, L[2]], other: Tile[bf16, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f32, L[2]], other: Tile[f32, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f16, L[2]], other: Tile[bf16, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[bf16, L[2]], other: Tile[f16, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f16, L[2]], other: Tile[f32, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f32, L[2]], other: Tile[f16, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[bf16, L[2]], other: Tile[f32, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f32, L[2]], other: Tile[bf16, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f8e4m3fn, L[2]], other: Tile[f8e4m3fn, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f8e4m3fn, L[2]], other: Tile[f8e5m2, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f8e5m2, L[2]], other: Tile[f8e4m3fn, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f8e5m2, L[2]], other: Tile[f8e5m2, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def __matmul__(self: Tile[f64, L[2]], other: Tile[f64, L[2]]) -> Tile[f64, L[2]]: ...

    @overload
    def __matmul__[I: Integer](self: Tile[I, L[2]], other: Tile[I, L[2]]) -> Tile[I, L[2]]: ...

    @overload
    def __matmul__[F: fp](self: Tile[F, L[2]], other: Tile[F, L[2]]) -> Tile[fp, L[2]]: ...

    @overload
    def __matmul__[F: fp](self: Tile[F], other: Tile[F]) -> Tile[fp, L[2]]: ...  # a slice of any rank; capture checks 2

    def __matmul__(self, other: Tile[E]) -> Tile:
        """Product with the default accumulator: float32 for fp8, f16, bf16 and f32, and float64 for f64.

        `acc += a @ b` compiles to one multiply-accumulate on the matrix unit of the target. A bare `a @ b` is the same
        product into a fresh float32 tile, so `s = q @ k.transpose()` needs no zeros.
        """
        intercepted_by_capture("Tile.__matmul__")

    def __iadd__[F: FloatingPoint](self, other: Tile[E] | Tile[F] | E | float) -> Tile[E, R]:
        """`acc += value`, a narrower float widened to the accumulator first (CONTRIBUTING rule 52)."""
        intercepted_by_capture("Tile.__iadd__")

    def __neg__(self) -> Tile[E, R]:
        intercepted_by_capture("Tile.__neg__")

    def __radd__(self, other: E | float) -> Tile[E, R]:
        intercepted_by_capture("Tile.__radd__")

    def __rmul__(self, other: E | float) -> Tile[E, R]:
        intercepted_by_capture("Tile.__rmul__")

    def __rsub__(self, other: E | float) -> Tile[E, R]:
        intercepted_by_capture("Tile.__rsub__")

    def __rtruediv__(self, other: E | float) -> Tile[E, R]:
        intercepted_by_capture("Tile.__rtruediv__")

    def abs[T: Integer | FloatingPoint, D: Rank](self: Tile[T, D]) -> Tile[T, D]:
        """Absolute value."""
        return math.abs(self)

    def abs_[T: Integer | FloatingPoint, D: Rank](self: Tile[T, D]) -> Tile[T, D]:
        """In place: absolute value."""
        return math.abs(self)

    @overload
    def add(self, other: E | float) -> Tile[E, R]: ...

    @overload
    def add(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[E, L[2]]: ...

    @overload
    def add(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[E, L[2]]: ...

    @overload
    def add[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[E, Q]: ...

    @overload
    def add[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[E]: ...

    def add[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X + other."""
        intercepted_by_capture("Tile.add")

    def add_[D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[E, R]:
        """In place: x + other."""
        intercepted_by_capture("Tile.add_")

    def cbrt[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Cube root."""
        return math.cbrt(self)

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

    def cbrt_(self) -> Tile[E, R]:
        """In place: cube root."""
        intercepted_by_capture("Tile.cbrt_")

    def ceil[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Round toward plus infinity."""
        return math.ceil(self)

    def ceil_(self) -> Tile[E, R]:
        """In place: round toward plus infinity."""
        intercepted_by_capture("Tile.ceil_")

    def clip[T: Ordered, D: Rank](self: Tile[T, D], low: T | float, high: T | float) -> Tile[T, D]:
        """Limit every element to [low, high]."""
        return math.clip(self, low, high)

    def clip_[T: Ordered, D: Rank](self: Tile[T, D], low: T | float, high: T | float) -> Tile[T, D]:
        """In place: limit every element to [low, high]."""
        return math.clip(self, low, high)

    def cos[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Cosine, in the version `method` names, as `math.cos`."""
        return math.cos(self, method=method)

    def cos_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: cosine, in the version `method` names."""
        intercepted_by_capture("Tile.cos_")

    @overload
    def div(self, other: E | float) -> Tile[E, R]: ...

    @overload
    def div(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[E, L[2]]: ...

    @overload
    def div(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[E, L[2]]: ...

    @overload
    def div[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[E, Q]: ...

    @overload
    def div[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[E]: ...

    def div[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X / other."""
        intercepted_by_capture("Tile.div")

    def div_[D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[E, R]:
        """In place: x / other."""
        intercepted_by_capture("Tile.div_")

    def dot[P: fp, Q: fp, Z: fp, A: fp](
        self: Tile[P, L[2]], other: Tile[Q, L[2]], *, D: type[Z], Acc: type[A]
    ) -> Tile[Z, L[2]]:
        """`a.dot(b, D=D, Acc=A)` is `a @ b` with both precisions named.
        The product is summed in `Acc` and converted once to `D`. Both keywords are required. Only a float32 `Acc`
        is realized by the current matrix
        route; any other accumulator is refused until the arithmetic lowering admits it.
        """
        intercepted_by_capture("Tile.dot")

    def erf[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Error function."""
        return math.erf(self)

    def erf_(self) -> Tile[E, R]:
        """In place: error function."""
        intercepted_by_capture("Tile.erf_")

    def exp[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """E^x, in the version `method` names, as `math.exp`."""
        return math.exp(self, method=method)

    def exp10[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """10^x."""
        return math.exp10(self)

    def exp10_(self) -> Tile[E, R]:
        """In place: 10^x."""
        intercepted_by_capture("Tile.exp10_")

    def exp2[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """2^x, in the version `method` names, as `math.exp2`."""
        return math.exp2(self, method=method)

    def exp2_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: 2^x, in the version `method` names."""
        intercepted_by_capture("Tile.exp2_")

    def exp_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: e^x, in the version `method` names."""
        intercepted_by_capture("Tile.exp_")

    def expm1[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """E^x - 1, accurate near zero, in the version `method` names, as `math.expm1`."""
        return math.expm1(self, method=method)

    def expm1_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: e^x - 1, accurate near zero, in the version `method` names."""
        intercepted_by_capture("Tile.expm1_")

    def floor[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Round toward minus infinity."""
        return math.floor(self)

    def floor_(self) -> Tile[E, R]:
        """In place: round toward minus infinity."""
        intercepted_by_capture("Tile.floor_")

    def fma[F: fp, D: Rank](self: Tile[F, D], b: Tile[F, D] | F | float, c: Tile[F, D] | F | float) -> Tile[F, D]:
        """X * b + c with one rounding."""
        return math.fma(self, b, c)

    def fma_[Q: Rank](self: Tile[E, Q], b: Tile[E, Q] | E | float, c: Tile[E, Q] | E | float) -> Tile[E, Q]:
        """In place: x * b + c with one rounding."""
        intercepted_by_capture("Tile.fma_")

    def gelu[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """X * Phi(x), the exact Gaussian form."""
        return math.gelu(self)

    def gelu_[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """In place: x * Phi(x), the exact Gaussian form."""
        return math.gelu(self)

    def log[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Natural logarithm, in the version `method` names, as `math.log`."""
        return math.log(self, method=method)

    def log10[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Base 10 logarithm, in the version `method` names, as `math.log10`."""
        return math.log10(self, method=method)

    def log10_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: base 10 logarithm, in the version `method` names."""
        intercepted_by_capture("Tile.log10_")

    def log1p[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Log(1 + x), accurate near zero, in the version `method` names, as `math.log1p`."""
        return math.log1p(self, method=method)

    def log1p_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: log(1 + x), accurate near zero, in the version `method` names."""
        intercepted_by_capture("Tile.log1p_")

    def log2[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Base 2 logarithm, in the version `method` names, as `math.log2`."""
        return math.log2(self, method=method)

    def log2_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: base 2 logarithm, in the version `method` names."""
        intercepted_by_capture("Tile.log2_")

    def log_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: natural logarithm, in the version `method` names."""
        intercepted_by_capture("Tile.log_")

    @property
    def log_softmax(self) -> Normalizing[E, R]:
        """X - logsumexp(x) over an axis, computed stably; the shape is unchanged. Floats of at most 32 bits fold the
        sum in f32 and return their type. A row with a NaN or +inf score raises ValueError, and a row whose every score
        is -inf or that has no valid element raises ZeroDivisionError."""
        intercepted_by_capture("Tile.log_softmax")

    @property
    def log_softmax_(self) -> InPlaceNormalizing[E, R]:
        """In place: `log_softmax` over each block, as `x.log_softmax_[1, 8]()`; the axis form has no in-place form."""
        intercepted_by_capture("Tile.log_softmax_")

    @property
    def logsumexp(self) -> FloatReduction[E, R]:
        """log(sum(e^x)) over an axis, computed stably, for float tiles only: an integer tile is refused.
        The result is the tile's type. Floats of at most 32 bits accumulate in f32 and a float64 in f64; `Acc=` and `D=`
        change the accumulator and the result independently. A row with a NaN or +inf score raises ValueError, and a row
        whose every score is -inf or that has no valid element raises ZeroDivisionError."""
        return FloatReduction(self)

    @property
    def conv(self) -> Convolution[E, R]:
        """`x.conv[k0, k1](w)`: the weighted sum of each valid window against the weight tile `w`, of the window's shape
        and dtype. Each axis is `k - 1` lanes shorter, so `pad` first for a same-size result."""
        intercepted_by_capture("Tile.conv")

    @property
    def map(self) -> Mapper[E, R]:
        """Apply a device function to the whole tile, as `fn(self)`: a `@kernel` function, a lambda or `@intrinsic`.
        Subscripted with block sizes, `x.map[2, 2](f)` applies it to each block instead."""
        intercepted_by_capture("Tile.map")

    @property
    def map_(self) -> InPlaceMapper[E, R]:
        """In place: apply a device function to the whole tile, as `self = fn(self)`; the dtype and shape are kept.
        Subscripted with block sizes, `x.map_[2, 2](f)` writes each block over the block it read."""
        intercepted_by_capture("Tile.map_")

    @property
    def max(self) -> Extremum[E, R]:
        """Largest over an axis."""
        return Extremum(self)

    @property
    def mean(self) -> FloatReduction[E, R]:
        """mean of the valid lanes over an axis, for float tiles only: an integer tile is refused.
        A proven-empty axis raises, a lane with none is NaN and is stored. The result is the tile's type. Floats of at
        most 32 bits accumulate in f32 and a float64 in f64; `Acc=` and `D=` change the accumulator and the result
        independently. An f32 accumulator rounds: 2**24 + 1 sums to 16777216."""
        return FloatReduction(self)

    @property
    def min(self) -> Extremum[E, R]:
        """Smallest over an axis."""
        return Extremum(self)

    def mma(
        self: Tile[E, L[2]],
        other: Tile[E, L[2]],
        acc: Tile[f32, L[2]],
        *,
        promote_every: int | None = None,
    ) -> Tile[f32, L[2]]:
        """Matrix multiply-accumulate into a float32 accumulator: acc + self @ other, in a fresh tile.

        Only float32 is realized by the current matrix route; another accumulator is refused until the arithmetic
        lowering admits it. `promote_every` (the Hopper FP8 partial promotion, a 13-bit fused total on wgmma) is
        refused until #num-opaque lowers it.
        """
        intercepted_by_capture("Tile.mma")

    @overload
    def mul(self, other: E | float) -> Tile[E, R]: ...

    @overload
    def mul(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[E, L[2]]: ...

    @overload
    def mul(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[E, L[2]]: ...

    @overload
    def mul[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[E, Q]: ...

    @overload
    def mul[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[E]: ...

    def mul[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X * other."""
        intercepted_by_capture("Tile.mul")

    def mul_[D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[E, R]:
        """In place: x * other."""
        intercepted_by_capture("Tile.mul_")

    @property
    def norm(self) -> FloatReduction[E, R]:
        """Euclidean norm over an axis, for float tiles only: an integer tile is refused.
        The result is the tile's type. Floats of at most 32 bits accumulate in f32 and a float64 in f64; `Acc=` and
        `D=` change the accumulator and the result independently. An f32 accumulator rounds: 2**24 + 1 sums to
        16777216."""
        return FloatReduction(self)

    @property
    def pad(self) -> Padding[E, R]:
        """`x.pad[before, after](fill)`: each axis grows by `before` and `after` lanes, and the lanes the operand does
        not hold take `fill`, so the padded tile has no invalid lane."""
        intercepted_by_capture("Tile.pad")

    def relayout(self, order: L["blocked", "cyclic"]) -> Tile[E, R]:
        """`x.relayout(order)`: the same tile with its elements dealt to the lanes in `order`. An element that changes
        lane goes through shared memory, between barriers the relayout places itself."""
        intercepted_by_capture("Tile.relayout")

    @property
    def reshape(self) -> Reshaping[E]:
        """`x.reshape[rows, cols, ...]()`: the same elements in row-major order under a new shape of the same size."""
        intercepted_by_capture("Tile.reshape")

    def fragment(self) -> list[E]:
        """`x.fragment()`: the element that this lane holds in each register, in register order, so thread code works on
        its own elements. The inverse of `from_fragment`."""
        intercepted_by_capture("Tile.fragment")

    def from_fragment(self, values: Sequence[E | float]) -> Tile[E, R]:
        """The tile of `x`'s shape and layout holding `values[register]` in each lane's register.

        One value per register, it is the inverse of `fragment()`."""
        intercepted_by_capture("Tile.from_fragment")

    @overload
    def pow[F: fp, Q: Rank](self: Tile[F, Q], other: F | float) -> Tile[F, Q]: ...

    @overload
    def pow[F: fp, Q: Rank](self: Tile[F, Q], other: Tile[F, Q]) -> Tile[F, Q]: ...

    @overload
    def pow[F: fp, D: Rank](self: Tile[F, R], other: Tile[F, D] | Tensor[F, D]) -> Tile[F]: ...

    def pow[F: fp, D: Rank, U: Rank](self: Tile[F, D], other: Tile[F, U] | Tensor[F, U] | F | float) -> Tile[F, Rank]:
        """X ** other."""
        return math.pow(self, other)

    def pow_[F: fp, D: Rank](self: Tile[F, D], other: Tile[F, D] | F | float) -> Tile[F, D]:
        """In place: x ** other."""
        return math.pow(self, other)

    @property
    def prod(self) -> ArithmeticReduction[E, R]:
        """product over an axis.
        The result is the tile's type. Floats of at most 32 bits accumulate in f32, a float64 in f64 and integers in
        their own type. `Acc=` and `D=` change the accumulator and the result independently. An f32 accumulator rounds:
        2**24 + 1 sums to 16777216."""
        return ArithmeticReduction(self)

    def recip[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """1 / x."""
        return math.recip(self)

    def recip_(self) -> Tile[E, R]:
        """In place: 1 / x."""
        intercepted_by_capture("Tile.recip_")

    def relu[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Max(x, 0)."""
        return math.relu(self)

    def relu_[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """In place: max(x, 0)."""
        return math.relu(self)

    def replace_eq[T: Scalar, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """Value where x == threshold, else x."""
        return math.replace_eq(self, threshold, value)

    def replace_eq_[T: Scalar, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """In place: value where x == threshold, else x."""
        return math.replace_eq(self, threshold, value)

    def replace_ge[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """Value where x >= threshold, else x."""
        return math.replace_ge(self, threshold, value)

    def replace_ge_[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """In place: value where x >= threshold, else x."""
        return math.replace_ge(self, threshold, value)

    def replace_gt[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """Value where x > threshold, else x."""
        return math.replace_gt(self, threshold, value)

    def replace_gt_[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """In place: value where x > threshold, else x."""
        return math.replace_gt(self, threshold, value)

    def replace_le[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """Value where x <= threshold, else x."""
        return math.replace_le(self, threshold, value)

    def replace_le_[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """In place: value where x <= threshold, else x."""
        return math.replace_le(self, threshold, value)

    def replace_lt[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """Value where x < threshold, else x."""
        return math.replace_lt(self, threshold, value)

    def replace_lt_[T: Ordered, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """In place: value where x < threshold, else x."""
        return math.replace_lt(self, threshold, value)

    def replace_nan[F: fp, D: Rank, U: Rank](self: Tile[F, D], value: Tile[F, U] | F | float) -> Tile[F, D]:
        """Value where x is NaN, else x; floats only."""
        return math.replace_nan(self, value)

    def replace_nan_[F: fp, D: Rank, U: Rank](self: Tile[F, D], value: Tile[F, U] | F | float) -> Tile[F, D]:
        """In place: value where x is NaN, else x; floats only."""
        return math.replace_nan(self, value)

    def replace_ne[T: Scalar, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """Value where x != threshold, else x."""
        return math.replace_ne(self, threshold, value)

    def replace_ne_[T: Scalar, D: Rank, U: Rank](
        self: Tile[T, D], threshold: Tile[T, U] | T | float, value: Tile[T, U] | T | float
    ) -> Tile[T, D]:
        """In place: value where x != threshold, else x."""
        return math.replace_ne(self, threshold, value)

    def round(self) -> Tile[E, R]:
        """Round half to even, as Python does; `round_away` rounds ties away from zero."""
        return math.round(self)

    def round_(self) -> Tile[E, R]:
        """In place: round half to even."""
        return math.round(self)

    def round_away[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Round half away from zero, as C's round does; `round` rounds ties to even."""
        return math.round_away(self)

    def round_away_[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """In place: round half away from zero."""
        return math.round_away(self)

    def rsqrt[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Reciprocal square root, in the version `method` names, as `math.rsqrt`."""
        return math.rsqrt(self, method=method)

    def rsqrt_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: reciprocal square root, in the version `method` names."""
        intercepted_by_capture("Tile.rsqrt_")

    def sigmoid[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """1 / (1 + e^-x)."""
        return math.sigmoid(self)

    def sigmoid_[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """In place: 1 / (1 + e^-x)."""
        return math.sigmoid(self)

    def silu[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """X * sigmoid(x)."""
        return math.silu(self)

    def silu_[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """In place: x * sigmoid(x)."""
        return math.silu(self)

    def sin[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Sine, in the version `method` names, as `math.sin`."""
        return math.sin(self, method=method)

    def sin_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: sine, in the version `method` names."""
        intercepted_by_capture("Tile.sin_")

    @property
    def softmax(self) -> Normalizing[E, R]:
        """E^x / sum(e^x) over an axis, computed stably; the shape is unchanged. Floats of at most 32 bits fold the sum
        in f32 and return their type. A row with a NaN or +inf score raises ValueError, and a row whose every score is
        -inf or that has no valid element raises ZeroDivisionError; a -inf score beside a finite one weighs 0."""
        intercepted_by_capture("Tile.softmax")

    @property
    def softmax_(self) -> InPlaceNormalizing[E, R]:
        """In place: `softmax` over each block, as `x.softmax_[1, 8]()`; the axis form has no in-place form."""
        intercepted_by_capture("Tile.softmax_")

    def softplus[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Log(1 + e^x)."""
        return math.softplus(self)

    def softplus_[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """In place: log(1 + e^x)."""
        return math.softplus(self)

    def is_[S: Scalar, D: Rank](self: Tile[S, D], classes: Class) -> Tile[u1, D]:
        """Whether each element is in one of the IEEE 754 classes `classes` names: `x.is_(T.nan | T.inf)`."""
        return math.is_(self, classes)

    def sqrt[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Square root."""
        return math.sqrt(self)

    def sqrt_(self) -> Tile[E, R]:
        """In place: square root."""
        intercepted_by_capture("Tile.sqrt_")

    @overload
    def sub(self, other: E | float) -> Tile[E, R]: ...

    @overload
    def sub(self: Tile[E, L[2]], other: Tile[E, L[1]]) -> Tile[E, L[2]]: ...

    @overload
    def sub(self: Tile[E, L[1]], other: Tile[E, L[2]]) -> Tile[E, L[2]]: ...

    @overload
    def sub[Q: Rank](self: Tile[E, Q], other: Tile[E, Q]) -> Tile[E, Q]: ...

    @overload
    def sub[D: Rank](self, other: Tile[E, D] | Tensor[E, D]) -> Tile[E]: ...

    def sub[T: Scalar, D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[T, Rank]:
        """X - other."""
        intercepted_by_capture("Tile.sub")

    def sub_[D: Rank](self, other: Tile[E, D] | Tensor[E, D] | E | float) -> Tile[E, R]:
        """In place: x - other."""
        intercepted_by_capture("Tile.sub_")

    @property
    def sum(self) -> ArithmeticReduction[E, R]:
        """sum over an axis.
        The result is the tile's type. Floats of at most 32 bits accumulate in f32, a float64 in f64 and integers in
        their own type. `Acc=` and `D=` change the accumulator and the result independently. An f32 accumulator rounds:
        2**24 + 1 sums to 16777216."""
        return ArithmeticReduction(self)

    def tanh[F: fp, D: Rank](self: Tile[F, D], *, method: Method | None = None) -> Tile[F, D]:
        """Hyperbolic tangent, in the version `method` names, as `math.tanh`."""
        return math.tanh(self, method=method)

    def tanh_(self, *, method: Method | None = None) -> Tile[E, R]:
        """In place: hyperbolic tangent, in the version `method` names."""
        intercepted_by_capture("Tile.tanh_")

    @overload
    def to[U: Scalar](self, dtype: type[U], rounding: Rounding | None = None) -> Tile[U, R]: ...

    @overload
    def to(self, dtype: Selector, rounding: Rounding | None = None) -> Tile[FloatingPoint, R]: ...

    def to[U: Scalar](
        self, dtype: type[U] | Selector, rounding: Rounding | None = None
    ) -> Tile[U, R] | Tile[FloatingPoint, R]:
        """Convert every element.

        A selector such as `T.fp.mmax(16)` converts to whatever the target resolves it to, and a rounding mode such as
        `T.rd` names the side a conversion that rounds goes to."""
        intercepted_by_capture("Tile.to")

    @property
    def real[F: FloatingPoint](self: Tile[cfp[F], R]) -> Tile[F, R]:
        """The real part of each element of a complex tile, a float of the type of the parts."""
        intercepted_by_capture("Tile.real")

    @property
    def imag[F: FloatingPoint](self: Tile[cfp[F], R]) -> Tile[F, R]:
        """The imaginary part of each element of a complex tile."""
        intercepted_by_capture("Tile.imag")

    def conj[F: FloatingPoint](self: Tile[cfp[F], R]) -> Tile[cfp[F], R]:
        """The conjugate of each element of a complex tile."""
        intercepted_by_capture("Tile.conj")

    def view[U: Scalar](self, dtype: type[U]) -> Tile[U, R]:
        """The bits of every element read as `dtype`, of the same width: `bitcast` applied to each element."""
        intercepted_by_capture("Tile.view")

    def to_(self, dtype: type[E]) -> Tile[E, R]:
        """In place: a tile keeps its element type, so only its own dtype is admitted; `to` converts into a new tile."""
        intercepted_by_capture("Tile.to_")

    def cumsum(self: Tile[E, L[2]], axis: int = -1, *, exclusive: bool = False) -> Tile[E, L[2]]:
        """The running sum along `axis` (1 for each row, 0 for each column) of a rank-2 tile, inclusive unless
        `exclusive=True`, which starts each row at zero. A row must fit a warp register: a power of two up to 32 that
        divides 32, or a multiple of 32; a float sum accumulates in f32 for floats of at most 32 bits. A column scan
        (axis 0) is the row scan of the transposed tile, so the tile must hold the whole column: a block scans only the
        rows of its own tile. A target whose warp has one lane (the CPU) refuses it: `cumsum()` is not available on a
        one-lane warp target. A kernel construct: capture reads `x.cumsum(axis=1)` in a @kernel function."""
        intercepted_by_capture("Tile.cumsum")

    def cumprod(self: Tile[E, L[2]], axis: int = -1, *, exclusive: bool = False) -> Tile[E, L[2]]:
        """The running product along `axis` (1 for each row, 0 for each column) of a rank-2 tile, inclusive unless
        `exclusive=True`, which starts each row at one. Floats of at most 32 bits accumulate in f32, and an integer
        wraps in its own type. It takes the rows `cumsum` takes, and a target whose warp has one lane refuses it by
        name, as `cumsum` does. A kernel construct: capture reads `x.cumprod(axis=1)` in a @kernel function."""
        intercepted_by_capture("Tile.cumprod")

    def flip(self: Tile[E, L[2]], axis: int) -> Tile[E, L[2]]:
        """The elements of a rank-2 tile in reverse order along `axis` (torch's `flip`): axis 1 reverses each row,
        axis 0 reverses each column. Every target runs it, since it moves values and combines none. A kernel construct:
        capture reads `x.flip(1)` in a @kernel function."""
        intercepted_by_capture("Tile.flip")

    @overload
    def ein(self: Tile[E, L[2]], expr: str, other: Tile[E, L[2]]) -> Tile[f32, L[2]]: ...

    @overload
    def ein(self: Tile[E, L[2]], expr: str, other: Tile[E, L[2]], *, op: Elementwise) -> Tile[E, L[2]]: ...

    @overload
    def ein(self: Tile[E, L[2]], expr: str, *, op: str) -> Tile[E, L[1]]: ...  # capture refuses an op it does not run

    def ein(self, expr: str, other: Tile | None = None, *, op: str | None = None) -> Tile:
        """Index-string tile operations, captured in a kernel: `a.ein("m k, k n -> m n", b)` is `a @ b` in an f32 tile,
        and `a.ein("a [b] -> a", op="sum")` reduces the bracketed axis with sum, mean, max or min. The string and the op
        are literals, read at capture by the notation of `Tensor.ein`, which refuses an op outside those four by name.
        Other orientations need `Tile.transpose`, which is not built yet, and are refused by name."""
        intercepted_by_capture("Tile.ein")

    def transpose(self: Tile[E, L[2]]) -> Tile[E, L[2]]:
        """The transpose of a matrix tile: element (i, j) of the result is element (j, i) of the operand. A kernel
        construct: capture reads `x.transpose()` in a @kernel function, so the host has no tile to transpose."""
        intercepted_by_capture("Tile.transpose")

    def trunc[F: fp, D: Rank](self: Tile[F, D]) -> Tile[F, D]:
        """Round toward zero."""
        return math.trunc(self)

    def trunc_(self) -> Tile[E, R]:
        """In place: round toward zero."""
        intercepted_by_capture("Tile.trunc_")

    @overload
    def where[Q: Rank](
        self: Tile[E, Q], condition: Tile[u1, Q] | Callable[[Tile[E, Q]], Tile[u1, Q]], other: E | float
    ) -> Tile[E, Q]: ...

    @overload
    def where[Q: Rank](
        self: Tile[E, Q],
        condition: Tile[u1, Q] | Callable[[Tile[E, Q]], Tile[u1, Q]],
        other: Tile[E, Q],
    ) -> Tile[E, Q]: ...

    @overload
    def where[Q: Rank, D: Rank, U: Rank](
        self: Tile[E, Q], condition: Tile[u1, D] | Callable[[Tile[E, Q]], Tile[u1, D]], other: Tile[E, U]
    ) -> Tile[E]: ...

    def where[Q: Rank, D: Rank, U: Rank](
        self: Tile[E, Q],
        condition: Tile[u1, D] | Callable[[Tile[E, Q]], Tile[u1, D]],
        other: Tile[E, U] | E | float,
    ) -> Tile[E]:
        """Elementwise `x` where the condition holds, else `other`; the shape rule is the one of `add`."""
        mask = condition if isinstance(condition, Tile) else condition(self)
        return math.where(mask, self, other)

    def where_[Q: Rank](
        self: Tile[E, Q],
        condition: Tile[u1, Q] | Callable[[Tile[E, Q]], Tile[u1, Q]],
        other: Tile[E, Q] | E | float,
    ) -> Tile[E, Q]:
        """In place: elementwise `x` where the condition holds, else `other`; the shape is the receiver's."""
        mask = condition if isinstance(condition, Tile) else condition(self)
        return math.where(mask, self, other)

    def _integer_operator[I: Integer, Q: Rank](self: Tile[I, Q], other: Tile[I, Q] | I | int) -> Tile[I, Q]:
        """An integer operator, elementwise in the tile's type; a shift keeps the type of its left operand."""
        intercepted_by_capture("an integer operator of Tile")

    __add__ = add

    __sub__ = sub

    __mul__ = mul

    __truediv__ = div

    __and__ = __or__ = __xor__ = __lshift__ = __rshift__ = __mod__ = __floordiv__ = _integer_operator

    __rand__ = __ror__ = __rxor__ = __rlshift__ = __rmod__ = __rfloordiv__ = _integer_operator


class Padding[E: Scalar, R: Rank = Rank]:
    """The `pad` step of a tile: subscripted with the lanes added before and after each axis, then called with the fill.
    The grown extents are runtime dimensions to the checker, so the padded tile keeps the rank of its operand."""

    def __getitem__(self, lanes: tuple[int, ...]) -> Callable[[E | float], Tile[E, R]]:
        intercepted_by_capture("Padding.__getitem__")


class Reshaping[E: Scalar]:
    """The `reshape` step of a tile: subscripted with the new extents, then called with nothing. The new rank is the
    number of extents."""

    @overload
    def __getitem__(self, extents: int) -> Callable[[], Tile[E, L[1]]]: ...

    @overload
    def __getitem__(self, extents: tuple[int, int]) -> Callable[[], Tile[E, L[2]]]: ...

    @overload
    def __getitem__(self, extents: tuple[int, int, int]) -> Callable[[], Tile[E, L[3]]]: ...

    @overload
    def __getitem__(self, extents: Sequence[int]) -> Callable[[], Tile[E]]: ...

    def __getitem__(self, extents: int | Sequence[int]) -> Callable[[], Tile[E]]:
        intercepted_by_capture("Reshaping.__getitem__")


class Convolution[E: Scalar, R: Rank = Rank]:
    """The `conv` step of a tile: subscripted with the window sizes, then called with the weight tile of that window.
    The window has the rank of its operand, and the result keeps that rank with runtime extents, as `pad` does."""

    def __getitem__[Q: Rank](self: Convolution[E, Q], window: _Blocks) -> Callable[[Tile[E, Q]], Tile[E, Q]]:
        intercepted_by_capture("Convolution.__getitem__")


class ArithmeticReduction[E: Scalar, R: Rank = Rank]:
    """The object `sum` and `prod` return: called for the axis form, subscripted for the block form. Its overloads are
    the accumulation policy of `krn.frontend.reductions`: the result is the tile's type unless `D=` names another, and
    the accumulator is f32 for a float of at most 32 bits, f64 for a float64 and the operand's type for an integer,
    unless `Acc=` names one."""

    def __init__(self, tile: Tile[E]) -> None:
        self.tile = tile

    @overload
    def __call__[F: fp](self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[True]) -> Tile[F, R]: ...

    @overload
    def __call__[I: Integer](self: ArithmeticReduction[I, R], axis: int = -1, *, keepdims: L[True]) -> Tile[I, R]: ...

    @overload
    def __call__[F: Scalar, A: Scalar](
        self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[True], Acc: type[A]
    ) -> Tile[F, R]: ...

    @overload
    def __call__[F: Scalar, D: Scalar](
        self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[True], D: type[D]
    ) -> Tile[D, R]: ...

    @overload
    def __call__[F: Scalar, A: Scalar, D: Scalar](
        self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[True], Acc: type[A], D: type[D]
    ) -> Tile[D, R]: ...

    @overload
    def __call__[F: fp](self: ArithmeticReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False) -> F: ...

    @overload
    def __call__[I: Integer](
        self: ArithmeticReduction[I, L[1]], axis: int = -1, *, keepdims: L[False] = False
    ) -> I: ...

    @overload
    def __call__[F: Scalar, A: Scalar](
        self: ArithmeticReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A]
    ) -> F: ...

    @overload
    def __call__[F: Scalar, D: Scalar](
        self: ArithmeticReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False, D: type[D]
    ) -> D: ...

    @overload
    def __call__[F: Scalar, A: Scalar, D: Scalar](
        self: ArithmeticReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A], D: type[D]
    ) -> D: ...

    @overload
    def __call__[F: fp](
        self: ArithmeticReduction[F, L[2]], axis: int = -1, *, keepdims: L[False] = False
    ) -> Tile[F, L[1]]: ...

    @overload
    def __call__[I: Integer](
        self: ArithmeticReduction[I, L[2]], axis: int = -1, *, keepdims: L[False] = False
    ) -> Tile[I, L[1]]: ...

    @overload
    def __call__[F: Scalar, A: Scalar](
        self: ArithmeticReduction[F, L[2]], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A]
    ) -> Tile[F, L[1]]: ...

    @overload
    def __call__[F: Scalar, D: Scalar](
        self: ArithmeticReduction[F, L[2]], axis: int = -1, *, keepdims: L[False] = False, D: type[D]
    ) -> Tile[D, L[1]]: ...

    @overload
    def __call__[F: Scalar, A: Scalar, D: Scalar](
        self: ArithmeticReduction[F, L[2]],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: type[A],
        D: type[D],
    ) -> Tile[D, L[1]]: ...

    @overload
    def __call__[F: fp](self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[False] = False) -> Tile[F]: ...

    @overload
    def __call__[I: Integer](
        self: ArithmeticReduction[I, R], axis: int = -1, *, keepdims: L[False] = False
    ) -> Tile[I]: ...

    @overload
    def __call__[F: Scalar, A: Scalar](
        self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A]
    ) -> Tile[F]: ...

    @overload
    def __call__[F: Scalar, D: Scalar](
        self: ArithmeticReduction[F, R], axis: int = -1, *, keepdims: L[False] = False, D: type[D]
    ) -> Tile[D]: ...

    @overload
    def __call__[F: Scalar, A: Scalar, D: Scalar](
        self: ArithmeticReduction[F, R],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: type[A],
        D: type[D],
    ) -> Tile[D]: ...

    def __call__[T: Scalar, A: Scalar](
        self,
        axis: int = -1,
        *,
        keepdims: bool = False,
        Acc: type[A] | None = None,
        D: type[T] | None = None,
    ) -> Tile[T] | T:
        intercepted_by_capture("ArithmeticReduction.__call__")

    @overload
    def __getitem__[F: fp](self: ArithmeticReduction[F, R], blocks: _Blocks) -> BlockCall[F, R]: ...

    @overload
    def __getitem__[I: Integer](self: ArithmeticReduction[I, R], blocks: _Blocks) -> BlockCall[I, R]: ...

    def __getitem__[T: Scalar](self, blocks: _Blocks) -> BlockCall[T, R]:
        intercepted_by_capture("ArithmeticReduction.__getitem__")


class FloatReduction[E: Scalar, R: Rank = Rank]:
    """The object `mean`, `norm` and `logsumexp` return: called for the axis form, subscripted for the block form, and
    only for float tiles. Its overloads follow the accumulation policy of `krn.frontend.reductions`, as
    `ArithmeticReduction` does, without the integer forms."""

    def __init__(self, tile: Tile[E]) -> None:
        self.tile = tile

    @overload
    def __call__[F: fp](self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[True]) -> Tile[F, R]: ...

    @overload
    def __call__[F: fp, A: Scalar](
        self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[True], Acc: type[A]
    ) -> Tile[F, R]: ...

    @overload
    def __call__[F: fp, D: Scalar](
        self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[True], D: type[D]
    ) -> Tile[D, R]: ...

    @overload
    def __call__[F: fp, A: Scalar, D: Scalar](
        self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[True], Acc: type[A], D: type[D]
    ) -> Tile[D, R]: ...

    @overload
    def __call__[F: fp](self: FloatReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False) -> F: ...

    @overload
    def __call__[F: Scalar, A: Scalar](
        self: FloatReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A]
    ) -> F: ...

    @overload
    def __call__[F: Scalar, D: Scalar](
        self: FloatReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False, D: type[D]
    ) -> D: ...

    @overload
    def __call__[F: Scalar, A: Scalar, D: Scalar](
        self: FloatReduction[F, L[1]], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A], D: type[D]
    ) -> D: ...

    @overload
    def __call__[F: fp](
        self: FloatReduction[F, L[2]], axis: int = -1, *, keepdims: L[False] = False
    ) -> Tile[F, L[1]]: ...

    @overload
    def __call__[F: fp, A: Scalar](
        self: FloatReduction[F, L[2]], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A]
    ) -> Tile[F, L[1]]: ...

    @overload
    def __call__[F: fp, D: Scalar](
        self: FloatReduction[F, L[2]], axis: int = -1, *, keepdims: L[False] = False, D: type[D]
    ) -> Tile[D, L[1]]: ...

    @overload
    def __call__[F: fp, A: Scalar, D: Scalar](
        self: FloatReduction[F, L[2]],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: type[A],
        D: type[D],
    ) -> Tile[D, L[1]]: ...

    @overload
    def __call__[F: fp](self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[False] = False) -> Tile[F]: ...

    @overload
    def __call__[F: fp, A: Scalar](
        self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[False] = False, Acc: type[A]
    ) -> Tile[F]: ...

    @overload
    def __call__[F: fp, D: Scalar](
        self: FloatReduction[F, R], axis: int = -1, *, keepdims: L[False] = False, D: type[D]
    ) -> Tile[D]: ...

    @overload
    def __call__[F: fp, A: Scalar, D: Scalar](
        self: FloatReduction[F, R],
        axis: int = -1,
        *,
        keepdims: L[False] = False,
        Acc: type[A],
        D: type[D],
    ) -> Tile[D]: ...

    def __call__[T: Scalar, A: Scalar](
        self,
        axis: int = -1,
        *,
        keepdims: bool = False,
        Acc: type[A] | None = None,
        D: type[T] | None = None,
    ) -> Tile[T] | T:
        intercepted_by_capture("FloatReduction.__call__")

    def __getitem__[F: fp](self: FloatReduction[F, R], blocks: _Blocks) -> BlockCall[F, R]:
        intercepted_by_capture("FloatReduction.__getitem__")


class Extremum[E: Scalar, R: Rank = Rank]:
    """The object `max` and `min` return: called for the axis form, subscripted for the block form."""

    def __init__(self, tile: Tile[E]) -> None:
        self.tile = tile

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[True]) -> Tile[E, R]: ...

    @overload
    def __call__(self: Extremum[E, L[1]], axis: int = -1, *, keepdims: L[False] = False) -> E: ...

    @overload
    def __call__(self: Extremum[E, L[2]], axis: int = -1, *, keepdims: L[False] = False) -> Tile[E, L[1]]: ...

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[False] = False) -> Tile[E]: ...

    def __call__(self, axis: int = -1, *, keepdims: bool = False) -> Tile[E] | E:
        intercepted_by_capture("Extremum.__call__")

    def __getitem__(self, blocks: _Blocks) -> BlockCall[E, R]:
        intercepted_by_capture("Extremum.__getitem__")


class ArgExtremum[E: Scalar, R: Rank = Rank]:
    """The object `argmax` and `argmin` return: called for the axis form, which yields the int32 index of each row."""

    def __init__(self, tile: Tile[E]) -> None:
        self.tile = tile

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[True]) -> Tile[i32, R]: ...

    @overload
    def __call__(self: ArgExtremum[E, L[2]], axis: int = -1, *, keepdims: L[False] = False) -> Tile[i32, L[1]]: ...

    @overload
    def __call__(self, axis: int = -1, *, keepdims: L[False] = False) -> Tile[i32]: ...

    def __call__(self, axis: int = -1, *, keepdims: bool = False) -> Tile[i32]:
        intercepted_by_capture("ArgExtremum.__call__")


class Normalizing[E: Scalar, R: Rank = Rank]:
    """The object `softmax` and `log_softmax` return: called for the axis form, subscripted for the block form, which
    keeps the shape."""

    def __call__(self, axis: int = -1) -> Tile[E, R]:
        intercepted_by_capture("Normalizing.__call__")

    def __getitem__(self, blocks: _Blocks) -> BlockCall[E, R]:
        intercepted_by_capture("Normalizing.__getitem__")


class InPlaceNormalizing[E: Scalar, R: Rank = Rank]:
    """The object `softmax_` and `log_softmax_` return: subscripted for the block form, the only in-place form of the
    normalizers."""

    def __getitem__(self, blocks: _Blocks) -> BlockCall[E, R]:
        intercepted_by_capture("InPlaceNormalizing.__getitem__")


class BlockCall[E: Scalar, R: Rank = Rank]:
    """The call of a block form: `x.max[2, 2](step=, dilation=)` takes each block of the tile. The result keeps the
    operand's rank, with runtime extents, as `pad` does."""

    def __call__(self, *, step: int | None = None, dilation: int | None = None) -> Tile[E, R]:
        intercepted_by_capture("BlockCall.__call__")


class Mapper[E: Scalar, R: Rank = Rank]:
    """The object `map` returns: called with a device function it maps the whole tile, and subscripted with block sizes
    it maps each block, a tile of the block's shape, which keeps the operand's shape."""

    def __call__[U: Scalar, Q: Rank](self: Mapper[E, Q], fn: Callable[[Tile[E, Q]], Tile[U, Q]]) -> Tile[U, Q]:
        intercepted_by_capture("Mapper.__call__")

    def __getitem__(self, blocks: _Blocks) -> BlockMapper[E, R]:
        intercepted_by_capture("Mapper.__getitem__")


class BlockMapper[E: Scalar, R: Rank = Rank]:
    """The call of a block map: `f` takes each block as a tile of the block's shape and returns a tile of that shape."""

    def __call__[U: Scalar, Q: Rank](self: BlockMapper[E, Q], fn: Callable[[Tile[E, Q]], Tile[U, Q]]) -> Tile[U, Q]:
        intercepted_by_capture("BlockMapper.__call__")


class InPlaceMapper[E: Scalar, R: Rank = Rank]:
    """The object `map_` returns: called with a device function it maps the whole tile in place, and subscripted with
    block sizes it maps each block in place, each written over the block it read."""

    def __call__[Q: Rank](self: InPlaceMapper[E, Q], fn: Callable[[Tile[E, Q]], Tile[E, Q]]) -> Tile[E, Q]:
        intercepted_by_capture("InPlaceMapper.__call__")

    def __getitem__(self, blocks: _Blocks) -> InPlaceBlockMapper[E, R]:
        intercepted_by_capture("InPlaceMapper.__getitem__")


class InPlaceBlockMapper[E: Scalar, R: Rank = Rank]:
    """The call of an in-place block map: `f` returns each block at its shape, written back over the block it read."""

    def __call__[Q: Rank](self: InPlaceBlockMapper[E, Q], fn: Callable[[Tile[E, Q]], Tile[E, Q]]) -> Tile[E, Q]:
        intercepted_by_capture("InPlaceBlockMapper.__call__")
