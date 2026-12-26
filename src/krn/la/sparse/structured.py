from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from ... import Matrix, Vector, storage, struct
from ..._internals.il.llvm import sparse_mma
from ...compiler.dtypes import from_sketch
from ...frontend.tensor import Tensor, product_call
from ...types import u32
from ...types.numbers.scalar import Scalar


class Pattern(ABC):
    """An N:M structured sparsity pattern: `n` nonzero entries kept in every group of `m` consecutive entries of a row.
    `encode` and `decode` map the kept positions of a group to the 4-bit code its metadata stores."""

    n: ClassVar[int]
    m: ClassVar[int]

    @classmethod
    def compress(cls, dense: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Values and within-group positions of the largest magnitudes, in column order.
        Both arrays have shape (rows, groups, n). Equal magnitudes keep the earlier column."""
        groups = _groups(dense, cls)
        if groups.dtype.kind in "iu":
            bits = groups.astype(np.uint64, copy=False)
            key = ~np.where(groups < 0, -bits, bits)
        else:
            key = -np.abs(groups.astype(np.float64, copy=False))
        order = np.argsort(key, axis=2, kind="stable")
        positions = np.sort(order[:, :, : cls.n], axis=2)
        return np.take_along_axis(groups, positions, axis=2), positions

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


@storage("rows", "columns", tag="pattern")
@struct
class NM[E: Scalar, P: Pattern]:
    """An N:M structured sparse matrix: the kept entries of each row, `n` for every `m` columns, and the metadata words
    that locate them inside their groups in the layout the sparse instruction of `E` reads."""

    values: Matrix[E]
    meta: Vector[u32]
    rows: u32
    columns: u32
    pattern: type[P]

    def storage_parameters(self) -> dict[str, int]:
        return {"n": self.pattern.n, "m": self.pattern.m}

    def __matmul__(self, other: Tensor) -> Tensor:
        return product_call()(self, other)

    @classmethod
    def prune[F: Scalar, Q: Pattern](cls, dense: Matrix[F], pattern: type[Q]) -> NM[F, Q]:
        """The matrix with the `n` largest magnitudes of every group of `m` kept, ties to the earlier entry. This
        changes the values: the entries it drops are zeroed."""
        host = dense.numpy()
        rows, columns = host.shape
        instruction = _instruction(dense.dtype, pattern, dense.device.target.arch)
        if np.isnan(host).any():
            selected, positions = pattern.compress(host)
            pruned = np.zeros_like(_groups(host, pattern))
            np.put_along_axis(pruned, positions, selected, axis=2)
            host = pruned.reshape(host.shape)
        values, meta = _pack(host, pattern, instruction)
        return _upload(dense, values, meta, rows, columns, pattern)

    @classmethod
    def from_dense[F: Scalar, Q: Pattern](cls, dense: Matrix[F], pattern: type[Q]) -> NM[F, Q]:
        """The matrix as it stands, which must already hold at most `n` nonzero entries in every group of `m`: a group
        with more is a named error, and `prune` is the explicit way to drop entries."""
        rows, columns = dense.shape
        if pattern is N2M4 and rows and columns and rows % 16 == columns % 32 == 0:
            from ...facts.targets import NV
            from ...types import bf16, f16

            if isinstance(dense.device.target, NV) and dense.dtype in (f16, bf16):
                from .pack import pack_pairs

                values, meta = pack_pairs(dense)
                return NM(values=values, meta=meta, rows=u32(rows), columns=u32(columns), pattern=pattern)
        host = dense.numpy()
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


def _placement(
    rows: int, chunks: int, instruction: sparse_mma.Instruction, pattern: type[Pattern]
) -> tuple[np.ndarray, np.ndarray]:
    """The metadata word and bit shift of every (row, group)."""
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
    values, kept = pattern.compress(dense)
    word, shift = _placement(rows, columns // pattern.m, instruction, pattern)
    words = np.zeros(int(word.max()) + 1, np.uint32)
    np.bitwise_or.at(words, word.ravel(), (pattern.encode(kept) << shift).ravel())
    return values.reshape(rows, -1), words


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
