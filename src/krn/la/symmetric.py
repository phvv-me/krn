"""A symmetric matrix that keeps its lower half and stays symmetric under the operations it offers."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import count
from typing import Self, overload

from .. import Matrix, T, Tensor, Vector, items, kernel, math, storage, struct
from .._internals.arithmetic import ceildiv
from ..compiler.dtypes import from_sketch
from ..frontend.memory import arange
from ..hw.routes import measured
from ..ops.held import held
from ..ops.product.stacks import stacks
from ..ops.tiles import coordinates, launches
from ..runtime.api import Device
from ..types import fp, u32
from ..types.numbers.floating import name_of

ROUND = 16
TILE = 32
LAUNCH_SECONDS = 1e-5
BANDWIDTH_GBS = 500.0

type Form = tuple[int, int, int, int]


@storage("rows")
@struct
class Symmetric[E: fp]:
    """The lower half of a symmetric matrix of `rows` rows, or of a stack of `matrices` of them, in one buffer.

    `values` holds the diagonal blocks of `block` rows, then the squares below them level by level, each level twice the
    side of the last (the recursive packed format). Every level is one stack of dense row-major matrices, so an update
    and a product take one batched product a level. Rows past `rows` in the last block are zero."""

    values: Vector[E]
    rows: u32
    matrices: u32
    block: u32
    levels: u32

    def __add__(self, other: Symmetric[E]) -> Symmetric[E]:
        """The sum, element by element of the halves."""
        return self._empty_like()._combine(other, self, 1.0, 1.0)

    @overload
    def __matmul__(self, other: Symmetric[E]) -> Symmetric[E]: ...
    @overload
    def __matmul__(self, other: Tensor[E]) -> Tensor[E]: ...
    def __matmul__(self, other: Tensor[E] | Symmetric[E]) -> Tensor[E] | Symmetric[E]:
        """The product with a matrix or a vector of `rows` rows, or with itself.

        `S @ S` is S Sᵀ, so it stays symmetric and takes half the work. The product of two different symmetric matrices
        is not symmetric: `a @ b.to_dense()`."""
        if other is self:
            return Symmetric.gram(self.to_dense())
        if isinstance(other, Symmetric):
            raise TypeError("the product of two symmetric matrices is not symmetric: write a @ b.to_dense()")
        if len(other.shape) == len(self.shape):
            return _product(self.values, other, *self._form)
        return _product(self.values, other.reshape(*other.shape, 1), *self._form).reshape(*other.shape)

    def __mul__(self, scale: float) -> Symmetric[E]:
        return self._empty_like()._combine(self, self, scale, 0.0)

    __rmul__ = __mul__

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the dense matrix, or of the dense stack."""
        n = int(self.rows)
        return (n, n) if self.matrices == 1 else (int(self.matrices), n, n)

    @property
    def _form(self) -> Form:
        return int(self.matrices), int(self.rows), int(self.block), int(self.levels)

    def add_(self, other: Symmetric[E], alpha: float = 1.0, beta: float = 1.0) -> Self:
        """S <- beta S + alpha other, in place."""
        return self._combine(other, self, alpha, beta)

    def congruence(self, a: Tensor[E]) -> Symmetric[E]:
        """A S Aᵀ, whose lower half alone is computed from A and S Aᵀ."""
        out = Symmetric.empty(a.shape[-2], self.values.dtype, a.device, int(self.matrices))
        _accumulate(out.values, a, _turned(self @ _turned(a)), *out._form, 1.0, 0.0)
        return out

    def diagonal(self) -> Tensor[E]:
        """The `rows` diagonal elements of each matrix."""
        matrices, rows, block, levels = self._form
        out = self.values.device._empty(self.values.dtype, matrices, rows)
        _diagonal(self._stored_diagonal(), out, block << levels)
        return out.reshape(*self.shape[:-1])

    def shift_(self, gamma: float) -> Self:
        """S <- S + gamma I, in place."""
        _, rows, block, levels = self._form
        _shift(self._stored_diagonal(), rows, block << levels, gamma)
        return self

    def storage_parameters(self) -> dict[str, int]:
        return {"matrices": int(self.matrices), "block": int(self.block), "levels": int(self.levels)}

    def to_dense(self) -> Tensor[E]:
        """The full matrix, both halves written from the lower one."""
        return _dense(self.values, *self._form).reshape(*self.shape)

    def update_(self, x: Tensor[fp], alpha: float = 1.0, beta: float = 1.0) -> Self:
        """S <- beta S + alpha X Xᵀ, in place, for X of `rows` rows (and `matrices` matrices).

        A transposed view is read where it lies, so `update_(samples.T)` adds samplesᵀ samples. X may hold halves where
        S holds f32."""
        _accumulate(self.values, x, x, *self._form, alpha, beta)
        return self

    @staticmethod
    def empty[F: fp](rows: int, dtype: type[F], device: Device, matrices: int = 1) -> Symmetric[F]:
        """A matrix of `rows` rows, or a stack of them, whose values are not set yet."""
        levels = _levels(rows, matrices, dtype, device)
        block = ROUND * ceildiv(max(rows, 1), ROUND << levels)
        blocks = matrices << levels
        values = device._empty(dtype, block * block * (blocks + blocks * ((1 << levels) - 1) // 2))
        return Symmetric(values, u32(rows), u32(matrices), u32(block), u32(levels))

    @classmethod
    def from_dense[F: fp](cls, dense: Tensor[F]) -> Symmetric[F]:
        """The lower half of a dense matrix or of each matrix of a stack; the upper one is not read."""
        rows = dense.shape[-1]
        out = Symmetric.empty(rows, dense.dtype, dense.device, dense.shape[0] if len(dense.shape) == 3 else 1)
        matrices, _, block, levels = out._form
        full = dense.reshape(matrices, rows, rows)
        for first, step, part in _parts(out.values, matrices, block, levels):
            _gather(full, part, first, step, part.shape[0] // matrices)
        return out

    @classmethod
    def gram[F: fp](cls, x: Tensor[F], alpha: float = 1.0) -> Symmetric[F]:
        """alpha X Xᵀ for a matrix X, or for each matrix of a stack."""
        out = Symmetric.empty(x.shape[-2], x.dtype, x.device, x.shape[0] if len(x.shape) == 3 else 1)
        _accumulate(out.values, x, x, *out._form, alpha, 0.0)
        return out

    @classmethod
    def zeros[F: fp](cls, rows: int, dtype: type[F], device: Device, matrices: int = 1) -> Symmetric[F]:
        """The zero matrix of `rows` rows, or a stack of them, from which updates start."""
        out = Symmetric.empty(rows, dtype, device, matrices)
        _fill(out.values, 0.0)
        return out

    def _combine(self, x: Symmetric[E], y: Symmetric[E], alpha: float, beta: float) -> Self:
        """This matrix set to alpha x + beta y."""
        if x._form != self._form:
            raise ValueError(f"expected a symmetric matrix of shape {self.shape} in the same blocks, got {x.shape}")
        _weighted(x.values, y.values, self.values, alpha, beta, added=beta != 0)
        return self

    def _empty_like(self) -> Symmetric[E]:
        return replace(self, values=self.values.device._empty(self.values.dtype, self.values.shape[0]))

    def _stored_diagonal(self) -> Tensor[E]:
        """The diagonal of each diagonal block, padding included, as a view."""
        matrices, _, block, levels = self._form
        size = self.values.view.itemsize
        return _view(self.values, 0, (matrices << levels, block), (block * block * size, (block + 1) * size))


@held
def _accumulate(
    values: Vector,
    a: Tensor,
    b: Tensor,
    matrices: int,
    rows: int,
    block: int,
    levels: int,
    alpha: float,
    beta: float,
) -> None:
    """The lower half of beta S + alpha A Bᵀ, for an A Bᵀ that is symmetric."""
    left = _padded(a, matrices, rows, block << levels)
    right = left if b is a else _padded(b, matrices, rows, block << levels)
    for first, step, part in _parts(values, matrices, block, levels):
        side = part.shape[1]
        stacks(_band(left, first, step, side), _turned(_band(right, 0, step, side)), part, alpha, beta)


def _band[F: fp](x: Tensor[F], first: int, step: int, side: int) -> Tensor[F]:
    """`side` rows of every `step` of a tall matrix, from row `first` on, as a stack that reads them in place."""
    rows, columns = x.view.byte_strides
    return _view(x, first * rows, (x.shape[0] // step, side, x.shape[1]), (step * rows, rows, columns))


@held
def _dense(values: Vector, matrices: int, rows: int, block: int, levels: int) -> Tensor:
    out = values.device._empty(values.dtype, matrices, rows, rows)
    tile = TILE if block % TILE == 0 else ROUND
    for first, step, part in _parts(values, matrices, block, levels):
        number, side, _ = part.shape
        for start, grid in launches(number * (side // tile) ** 2, values.device.adapter.limits.max_grid):
            _spread[grid, tile](part, out, start, first, step, number // matrices, diagonal=first == 0)
    return out


def _levels(rows: int, matrices: int, dtype: type[fp], device: Device) -> int:
    """How often the diagonal blocks are halved.

    Halving blocks of b rows spares an update b / 4 elements a row, read and written, and costs one more launch."""
    routes = measured(device.target.arch, "stacked", name_of(dtype)).values()
    launch = min((route.floor for route in routes), default=LAUNCH_SECONDS)
    rate = (device.adapter.peak.memory_bandwidth_gbs or BANDWIDTH_GBS) * 1e9
    size = matrices * rows * from_sketch(dtype).storage_bytes
    return next(level for level in count() if rows >> level <= 2 * ROUND or size * (rows >> level) / 2 <= launch * rate)


def _padded[F: fp](x: Tensor[F], matrices: int, rows: int, side: int) -> Tensor[F]:
    """X as one tall matrix of `side` rows a matrix: X itself where none is padding, else a copy with zero rows."""
    columns = x.shape[-1]
    if x.shape[-2] != rows or len(x.shape) != 2 + (matrices > 1) or x.shape[0] != (matrices if matrices > 1 else rows):
        raise ValueError(f"expected {rows} rows for each of {matrices} matrices, got an operand of shape {x.shape}")
    if side == rows and (matrices == 1 or x.layout.contiguous):
        return x.reshape(matrices * side, columns)
    out = x.device._empty(x.dtype, matrices * side, columns)
    _pad(_view(x, 0, (matrices, rows, columns), (0, *x.view.byte_strides)[-3:]), out, side)
    return out


def _parts[F: fp](values: Vector[F], matrices: int, block: int, levels: int) -> Iterator[tuple[int, int, Tensor[F]]]:
    """Each stack of the buffer: the row its first matrix starts at (0 on the diagonal), the rows from one matrix to the
    next, and the stack."""
    size, start = values.view.itemsize, 0
    for level in range(levels + 1):
        side, number = block << max(level - 1, 0), matrices << levels - level
        strides = (side * side * size, side * size, size)
        yield side if level else 0, block << level, _view(values, start, (number, side, side), strides)
        start += number * strides[0]


@held
def _product(values: Vector, x: Tensor, matrices: int, rows: int, block: int, levels: int) -> Tensor:
    """S X: every square times its columns of X, and its transpose times its rows."""
    side = block << levels
    right = _padded(x, matrices, rows, side)
    out = values.device._empty(values.dtype, *right.shape)
    for first, step, part in _parts(values, matrices, block, levels):
        height = part.shape[1]
        stacks(part, _band(right, 0, step, height), _band(out, first, step, height), beta=float(first > 0))
        if first:
            stacks(_turned(part), _band(right, first, step, height), _band(out, 0, step, height), beta=1.0)
    if side == rows:
        return out.reshape(*x.shape)
    if matrices == 1:
        return _view(out, 0, x.shape, out.view.byte_strides)
    cut = out.device._empty(out.dtype, matrices * rows, x.shape[-1])
    _pad(out.reshape(matrices, side, x.shape[-1]), cut, rows)
    return cut.reshape(*x.shape)


def _turned[F: fp](x: Tensor[F]) -> Tensor[F]:
    """The transpose of a matrix, or of each matrix of a stack, as a view."""
    *lead, rows, columns = range(len(x.shape))
    return x.transpose(*lead, columns, rows)


def _view[F: fp](x: Tensor[F], offset: int, shape: tuple[int, ...], strides: tuple[int, ...]) -> Tensor[F]:
    """The storage of x from `offset` bytes on, in another shape with strides in bytes."""
    return x._alias(replace(x.view, shape=shape, byte_strides=strides, byte_offset=x.view.byte_offset + offset))


@kernel
def _diagonal[E: T.fp](stored: Matrix[E], out: Matrix[E], side: T.i64) -> None:
    for p, i in items(out):
        row = p * side + i
        out[p, i] = stored[row // stored.shape[1], row % stored.shape[1]]


@kernel
def _fill[E: T.fp](out: Vector[E], value: T.f32) -> None:
    for i in items(out):
        out[i] = value


@kernel
def _gather[E: T.fp](dense: Tensor[E, T.L[3]], part: Tensor[E, T.L[3]], first: T.i64, step: T.i64, each: T.i64) -> None:
    """A stack of squares read from the lower half of dense matrices, zeros past their last row."""
    for square, i, j in items(part):
        corner = square % each * step
        row, col = corner + first + i, corner + j
        high, low = max(row, col), min(row, col)
        part[square, i, j] = dense[square // each, high, low] if high < dense.shape[1] else 0.0


@kernel
def _pad[E: T.fp](x: Tensor[E, T.L[3]], out: Matrix[E], side: T.i64) -> None:
    """Each matrix of x in `side` rows of a tall one, zeros where it has fewer and cut where it has more."""
    for i, j in items(out):
        row = i % side
        out[i, j] = x[i // side, row, j] if row < x.shape[1] else 0.0


@kernel
def _shift[E: T.fp](stored: Matrix[E], rows: T.i64, side: T.i64, gamma: T.f32) -> None:
    for p, i in items(stored):
        if (p * stored.shape[1] + i) % side < rows:
            stored[p, i] = stored[p, i].to(T.f32) + gamma


@kernel
def _spread[E: T.fp](
    part: Tensor[E, T.L[3]],
    out: Tensor[E, T.L[3]],
    start: T.i64,
    first: T.i64,
    step: T.i64,
    each: T.i64,
    tall=TILE,
    diagonal=False,
) -> None:
    """One tile of a stack of squares a block, written to both halves of dense matrices."""
    tiles = part.shape[1] // tall
    col, row, square = coordinates(start, tiles, tiles)
    y, x = row * tall, col * tall
    matrix, corner = square // each, square % each * step
    top, left = corner + first + y, corner + x
    if not diagonal or row >= col:
        tile = part[square, y : y + tall, x : x + tall]
        if diagonal:
            lower = arange(tall, 0, rank=2, start=y) >= arange(tall, 1, rank=2, start=x)
            tile = math.where(lower, tile, tile.transpose())
        out[matrix, top : top + tall, left : left + tall] = tile
        if not diagonal or row > col:
            out[matrix, left : left + tall, top : top + tall] = tile.transpose()


@kernel
def _weighted[E: T.fp](x: Vector[E], y: Vector[E], out: Vector[E], alpha: T.f32, beta: T.f32, added=True) -> None:
    for i in items(out):
        value = x[i].to(T.f32) * alpha
        if added:
            value += y[i].to(T.f32) * beta
        out[i] = value
