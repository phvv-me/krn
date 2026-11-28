"""Matrices whose layout parameter is the stored value dtype. Kernels accumulate in `T.acc` of the output dtype.

Row layouts share `row(i)`, yielding (column, value); COO uses atomic updates instead.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import ClassVar

import numpy as np

from .. import Matrix, T, Vector, atomic, items, kernel, math, static_assert, struct, target, warp
from .._internals.nvvm import sparse_mma
from ..compiler.dtypes import from_sketch
from ..types import Idx, fp, i64, u32
from ..types.numbers.scalar import Scalar


@struct
class Rows[F: fp](ABC):
    """A matrix stored by rows."""

    values: Vector[F]
    rows: u32
    columns: u32

    @abstractmethod
    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        """The (column, value) of the entries stored for row `i`, from the `first`-th on, every `step`-th."""


@struct
class Csr[F: fp](Rows[F]):
    """Compressed sparse row: the entries of a row are next to each other, from `indptr[row]` on."""

    indptr: Vector[u32]
    indices: Vector[u32]

    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        for k in range(self.indptr[i] + first, self.indptr[i + 1], step):
            yield self.indices[k], self.values[k]

    def validate(self) -> None:
        """Checks the structure on the device, raising IndexError at the first row or entry it refuses. The host
        builders check their arrays on upload, so this is for a structure made from raw device arrays, which a launch
        trusts."""
        device = self.values.device
        check_csr[device](self)
        device.sync()  # the check's error is raised here, at the call, and is consumed, so no later launch reports it


@struct
class Ell[F: fp](Rows[F]):
    """Ellpack: every row padded to `width` entries (value 0), stored column-major so neighboring rows are neighbors."""

    indices: Vector[u32]
    width: u32

    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        for k in range(first, self.width, step):
            slot = k * self.rows + u32(i)
            yield self.indices[slot], self.values[slot]


@struct
class Bsr[F: fp](Rows[F]):
    """Blocked CSR: dense `block` by `block` tiles (row-major inside), and one column index per tile, not per entry."""

    indptr: Vector[u32]
    indices: Vector[u32]
    block: u32

    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        block_row, inside = u32(i) // self.block, u32(i) % self.block
        start = self.indptr[block_row]
        for e in range(first, (self.indptr[block_row + 1] - start) * self.block, step):
            tile = start + e // self.block
            column = self.indices[tile] * self.block + e % self.block
            yield (
                column,
                self.values[(tile * self.block + inside) * self.block + e % self.block],
            )


@struct
class Dense[F: fp](Rows[F]):
    """A dense matrix, row-major: every column of every row is stored. The same protocol, so `spmv` is a `gemv`."""

    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        for k in range(first, self.columns, step):
            yield k, self.values[u32(i) * self.columns + k]


@struct
class Coo[F: fp]:
    """Coordinate: one (row, column, value) triple per entry, in any order. No row owns entries, so not `Rows`."""

    values: Vector[F]
    row_indices: Vector[u32]
    column_indices: Vector[u32]
    rows: u32
    columns: u32

    def validate(self) -> None:
        """Checks the triples on the device, raising IndexError at the first entry outside the matrix. A structure made
        from raw device arrays is trusted by a launch, so call this on it first."""
        device = self.values.device
        check_coo[device](self)
        device.sync()  # raised here at the call and consumed, as Csr.validate does


@kernel
def butterfly_steps(width: int) -> int:
    return width.bit_length() - 1


@kernel
def lane_sum[F: fp](x: F) -> F:
    """The sum over the lanes of a warp, whatever their number."""
    static_assert(target.warp_size & (target.warp_size - 1) == 0, "the lane count must be a power of two")
    for step in range(butterfly_steps(target.warp_size)):
        x += warp.shfl_xor(x, 1 << step)
    return x


@kernel
def spmv[A: fp, X: fp, Y: fp](a: Rows[A], x: Vector[X], y: Vector[Y]) -> None:
    """y = A x, a thread to a row. Each product is fused into the running sum, kept in `T.acc` of the output type."""
    for i in items(a.rows):
        y[i] = 0.0
        total = y[i].to(T.acc(y.dtype))
        for c, v in a.row(i):
            total = math.fma(v.to(T.acc(y.dtype)), x[c].to(T.acc(y.dtype)), total)
        y[i] = total.to(y.dtype)


@kernel
def spmv_vector[A: fp, X: fp, Y: fp](a: Rows[A], x: Vector[X], y: Vector[Y]) -> None:
    """y = A x, a warp to a row: the lanes stride over its entries, then add up. Long rows cost no serial chain."""
    for t in items(a.rows * warp.size()):
        i = t // i64(warp.size())
        y[i] = 0.0  # every lane writes the same zero before the lanes' collective, which seeds each partial
        partial = y[i].to(T.acc(y.dtype))
        for c, v in a.row(i, warp.lane(), warp.size()):
            partial = math.fma(v.to(T.acc(y.dtype)), x[c].to(T.acc(y.dtype)), partial)
        total = lane_sum(partial)
        if warp.lane() == 0:
            y[i] = total.to(y.dtype)


@kernel
def clear[F: fp](y: Vector[F]) -> None:
    for i in items(y.shape[0]):
        y[i] = 0.0


@kernel
def spmv_coo[A: fp, X: fp, Y: fp](a: Coo[A], x: Vector[X], y: Vector[Y]) -> None:
    """y += A x, a thread to an entry and an atomic add into the row. `y` starts at zero (see `clear`)."""
    for k in items(a.values.shape[0]):
        atomic.add(
            y,
            a.row_indices[k],
            a.values[k].to(y.dtype) * x[a.column_indices[k]].to(y.dtype),
        )


@kernel
def check_csr[F: fp](a: Csr[F]) -> None:
    """Refuses a row whose extent decreases or runs past the stored entries, and an entry whose column is outside."""
    for i in items(a.rows):
        start, end = a.indptr[i], a.indptr[i + 1]
        if end < start:
            raise IndexError(f"indptr decreases at row {i}: {start} then {end}")
        if end > a.values.shape[0]:
            raise IndexError(f"row {i} ends at {end}, past the {a.values.shape[0]} stored entries")
        _check_columns(a, start, end)


@kernel
def _check_columns(a, start, end):
    """Refuses an entry from `start` to `end` whose column is outside the matrix."""
    for k in range(start, end):
        if a.indices[k] >= a.columns:
            raise IndexError(f"column index {a.indices[k]} of entry {k} is outside the {a.columns} columns")


@kernel
def check_coo[F: fp](a: Coo[F]) -> None:
    """Refuses an entry whose row or column is outside the matrix."""
    for k in items(a.values.shape[0]):
        if a.row_indices[k] >= a.rows:
            raise IndexError(f"row index {a.row_indices[k]} of entry {k} is outside the {a.rows} rows")
        if a.column_indices[k] >= a.columns:
            raise IndexError(f"column index {a.column_indices[k]} of entry {k} is outside the {a.columns} columns")


@kernel
def spmm[A: fp, X: fp, Y: fp](a: Rows[A], b: Matrix[X], c: Matrix[Y]) -> None:
    """C = A B, a thread to an element of C. Each product is fused into the running sum, kept in `T.acc` of C's type."""
    n = b.shape[1]
    for t in items(a.rows * n):
        i, j = divmod(t, i64(n))
        c[i, j] = 0.0
        total = c[i, j].to(T.acc(c.dtype))
        for k, v in a.row(i):
            total = math.fma(v.to(T.acc(c.dtype)), b[k, j].to(T.acc(c.dtype)), total)
        c[i, j] = total.to(c.dtype)


@kernel
def sddmm[P: fp, A: fp, B: fp, Y: fp](pattern: Csr[P], a: Matrix[A], b: Matrix[B], out: Vector[Y]) -> None:
    """The entries of A B that the pattern keeps, each the dot product of a row of A and a column of B, with each
    product fused into the running sum."""
    for i in items(pattern.rows):
        for k in range(pattern.indptr[i], pattern.indptr[i + 1]):
            out[k] = 0.0
            total = out[k].to(T.acc(out.dtype))
            for d in range(a.shape[1]):
                total = math.fma(a[i, d].to(T.acc(out.dtype)), b[d, pattern.indices[k]].to(T.acc(out.dtype)), total)
            out[k] = total.to(out.dtype)


@kernel
def spgemm[A: fp, B: fp, C: fp](a: Rows[A], b: Rows[B], c: Matrix[C]) -> None:
    """C = A B for two row layouts, a thread to a row of dense C."""
    for i in items(a.rows):
        for column in range(c.shape[1]):
            c[i, column] = 0.0
        for k, v in a.row(i):
            for j, w in b.row(i64(k)):
                c[i, j] = math.fma(v.to(c.dtype), w.to(c.dtype), c[i, j])


class Pattern(ABC):
    """An N:M structured sparsity pattern: `n` nonzero entries kept in every group of `m` consecutive entries of a row.
    `encode` and `decode` map the kept positions of a group to the 4-bit code its metadata stores."""

    n: ClassVar[int]
    m: ClassVar[int]

    @classmethod
    @abstractmethod
    def encode(cls, kept: np.ndarray) -> np.ndarray:
        """The code of each group, from its `n` kept positions along the last axis, in position order."""

    @classmethod
    @abstractmethod
    def decode(cls, code: np.ndarray) -> np.ndarray:
        """The `n` kept positions along the last axis of each group, from its code."""


class N2M4(Pattern):
    """2:4: two of every four entries are nonzero, stored as two 2-bit indices, code `index0 | index1 << 2`. The pattern
    of f16, bf16, s8, u8, e4m3 and e5m2 operands."""

    n = 2
    m = 4

    @classmethod
    def encode(cls, kept: np.ndarray) -> np.ndarray:
        return (kept[..., 0] | (kept[..., 1] << 2)).astype(np.uint32)

    @classmethod
    def decode(cls, code: np.ndarray) -> np.ndarray:
        return np.stack([code & 3, (code >> 2) & 3], axis=-1)


class N1M2(Pattern):
    """1:2: one of every two entries is nonzero, coded 0b0100 for index 0 and 0b1110 for index 1. The pattern of tf32
    operands."""

    n = 1
    m = 2

    @classmethod
    def encode(cls, kept: np.ndarray) -> np.ndarray:
        return np.where(kept[..., 0] == 0, 4, 14).astype(np.uint32)

    @classmethod
    def decode(cls, code: np.ndarray) -> np.ndarray:
        return (code == 14).astype(np.int64)[..., None]


@struct
class NM[E: Scalar, P: Pattern]:
    """An N:M structured sparse matrix: the kept entries of each row, `n` for every `m` columns, and the metadata words
    that locate them inside their groups in the layout the sparse instruction of `E` reads. Build it with `NM.prune`,
    which keeps the largest entries, or `NM.from_dense`, which refuses a matrix that breaks the pattern; `to_dense` is
    the explicit way back. `pattern` is the class the matrix was built with, which the layout depends on."""

    values: Matrix[E]
    meta: Vector[u32]
    rows: u32
    columns: u32
    pattern: type[P]

    @classmethod
    def prune[F: Scalar, Q: Pattern](cls, dense: Matrix[F], pattern: type[Q]) -> NM[F, Q]:
        """The matrix with the `n` largest magnitudes of every group of `m` kept, ties to the earlier entry. This
        changes the values: the entries it drops are zeroed."""
        host = dense.numpy()
        rows, columns = host.shape
        instruction = _instruction(dense.dtype, pattern, dense.device.target.arch)
        values, meta = _pack(_pruned(host, pattern), pattern, instruction)
        return _upload(dense, values, meta, rows, columns, pattern)

    @classmethod
    def from_dense[F: Scalar, Q: Pattern](cls, dense: Matrix[F], pattern: type[Q]) -> NM[F, Q]:
        """The matrix as it stands, which must already hold at most `n` nonzero entries in every group of `m`: a group
        with more is a named error, and `prune` is the explicit way to drop entries."""
        host = dense.numpy()
        rows, columns = host.shape
        _check_pattern(host, pattern)
        instruction = _instruction(dense.dtype, pattern, dense.device.target.arch)
        values, meta = _pack(host, pattern, instruction)
        return _upload(dense, values, meta, rows, columns, pattern)

    def to_dense(self) -> np.ndarray:
        """The dense matrix of this one, zeros where the pattern dropped entries, read back to the host."""
        instruction = _instruction(self.values.dtype, self.pattern, self.values.device.target.arch)
        return _unpack(
            self.values.numpy(), self.meta.numpy(), int(self.rows), int(self.columns), self.pattern, instruction
        )


def _instruction(dtype: type[Scalar], pattern: type[Pattern], target: str) -> sparse_mma.Instruction:
    """The sparse instruction that multiplies `dtype` operands under `pattern` on `target`, whose metadata layout the
    packing follows. A dtype and pattern without a row are refused by name."""
    return sparse_mma.instruction(from_sketch(dtype), pattern.n, pattern.m, target)


def _check_tiles(rows: int, columns: int, k: int) -> None:
    """The instruction tiles a matrix in 16 by `k` blocks, one warp's operand: a named error otherwise."""
    if rows % 16 or columns % k:
        raise ValueError(
            f"the sparse instruction lays a matrix out in 16 by {k} blocks, one per warp operand, so {rows} by "
            f"{columns} does not fit: pad the rows to a multiple of 16 and the columns to a multiple of {k}"
        )


def _groups(dense: np.ndarray, pattern: type[Pattern]) -> np.ndarray:
    """The rows of `dense` as groups of `m` consecutive columns. A column count that fills no whole group is refused by
    name, with the padding that makes it fit: a zero keeps any pattern."""
    rows, columns = dense.shape
    if columns % pattern.m:
        raise ValueError(
            f"the column count must be a multiple of {pattern.m} ({pattern.n}:{pattern.m} pattern groups {pattern.m} "
            f"consecutive columns), but the matrix has {columns} columns: pad it with zero columns to a multiple of "
            f"{pattern.m}, since a zero keeps the pattern (the instruction's own tile width is checked after this)"
        )
    return dense.reshape(rows, columns // pattern.m, pattern.m)


def _check_pattern(dense: np.ndarray, pattern: type[Pattern]) -> None:
    """Refuse a matrix with more than `n` nonzero entries in some group of `m`, naming the first such group."""
    groups = _groups(dense, pattern)
    counts = np.count_nonzero(groups, axis=2)
    if (broken := np.argwhere(counts > pattern.n)).size:
        row, group = (int(i) for i in broken[0])
        start = group * pattern.m
        raise ValueError(
            f"row {row} has {int(counts[row, group])} nonzero entries in columns {start} to {start + pattern.m - 1}, "
            f"and {pattern.__name__} keeps {pattern.n}: call NM.prune(x, {pattern.__name__}) to keep the largest "
            f"{pattern.n} of each group"
        )


def _kept(groups: np.ndarray, n: int) -> np.ndarray:
    """The positions of the `n` largest magnitudes of each group (last axis), ties to the earlier one, in position
    order. The magnitudes are taken in float64, so an unsigned or minimal integer does not wrap."""
    return np.sort(np.argsort(-np.abs(groups.astype(np.float64)), axis=2, kind="stable")[:, :, :n], axis=2)


def _pruned(dense: np.ndarray, pattern: type[Pattern]) -> np.ndarray:
    """The dense matrix with every group of `m` reduced to its `n` largest magnitudes, in position order."""
    rows, columns = dense.shape
    groups = _groups(dense, pattern)
    keep = _kept(groups, pattern.n)
    pruned = np.zeros_like(groups)
    np.put_along_axis(pruned, keep, np.take_along_axis(groups, keep, axis=2), axis=2)
    return pruned.reshape(rows, columns)


def _placement(
    rows: int, chunks: int, instruction: sparse_mma.Instruction, pattern: type[Pattern]
) -> tuple[np.ndarray, np.ndarray]:
    """The metadata word and bit shift of every (row, group). Word `((rb * 8 + g) * slots + slot) * steps + step` of the
    16-row block `rb`, row group `g`, slot and K step is read by lane `4g + (t & (slots - 1))`, so the steps of one run
    are adjacent words and a stage copies its run as one chunk. In `pair` layout (f16, bf16) the word holds rows g and
    g+8 for four groups each; in `quad` (tf32) it holds rows g and g+8 for four 2-wide groups; in `row` (8-bit) it
    holds one row's groups of a half step, eight of them."""
    per_step = instruction.k // pattern.m
    steps = chunks // per_step
    r = np.arange(rows)[:, None]
    c = np.arange(chunks)[None, :]
    rb, half, g = r // 16, (r % 16) // 8, r % 8
    step, within = c // per_step, c % per_step
    if instruction.metadata == "pair":
        slot, shift = within // 4, 16 * half + 4 * (within % 4)
    elif instruction.metadata == "quad":
        slot, shift = np.zeros_like(within), 16 * half + 4 * within
    else:
        slot, shift = half + 2 * (within // 8), 4 * (within % 8)
    word = ((rb * 8 + g) * instruction.slots + slot) * steps + step
    shape = (rows, chunks)
    return np.broadcast_to(word, shape), np.broadcast_to(shift, shape).astype(np.uint32)


def _pack(
    dense: np.ndarray, pattern: type[Pattern], instruction: sparse_mma.Instruction
) -> tuple[np.ndarray, np.ndarray]:
    """The kept values of an N:M matrix, in position order (rows by columns * n / m), and the metadata words that hold
    each group's code at the word and bit `_placement` names for it."""
    rows, columns = dense.shape
    _check_tiles(rows, columns, instruction.k)
    groups = dense.reshape(rows, columns // pattern.m, pattern.m)
    kept = _kept(groups, pattern.n)
    values = np.take_along_axis(groups, kept, axis=2).reshape(rows, columns // pattern.m * pattern.n)
    word, shift = _placement(rows, columns // pattern.m, instruction, pattern)
    words = np.zeros(int(word.max()) + 1, np.uint32)
    np.bitwise_or.at(words, word.ravel(), (pattern.encode(kept) << shift).ravel())
    return values, words


def _unpack(
    values: np.ndarray,
    meta: np.ndarray,
    rows: int,
    columns: int,
    pattern: type[Pattern],
    instruction: sparse_mma.Instruction,
) -> np.ndarray:
    """The dense matrix that `_pack` read: each kept value lands at the position its code names in its group."""
    chunks = columns // pattern.m
    word, shift = _placement(rows, chunks, instruction, pattern)
    code = (meta[word].astype(np.int64) >> shift) & 0xF
    dense = np.zeros((rows, chunks, pattern.m), values.dtype)
    np.put_along_axis(dense, pattern.decode(code), values.reshape(rows, chunks, pattern.n), axis=2)
    return dense.reshape(rows, columns)


def _upload(dense: Matrix, values: np.ndarray, meta: np.ndarray, rows: int, columns: int, pattern: type[Pattern]) -> NM:
    """The packed arrays on the device of `dense`, as an `NM` of `pattern`."""
    device = dense.device
    return NM(
        values=device._upload(values),
        meta=device._upload(meta),
        rows=u32(rows),
        columns=u32(columns),
        pattern=pattern,
    )
