from typing import Literal, NamedTuple, overload

import numpy as np

from ...frontend.memory import Vector
from ...runtime.api import Device
from ...runtime.arguments import card_types
from ...types import bf16, f16, f32, f64, fp, u32
from .rows import SUPPORT_ROWS, UNKNOWN_PERCENT, Bsr, Coo, Csr, Dense, Ell, OrderedCoo


def _storage_dtype(dtype: type[fp]) -> np.dtype:
    """Host encoding of the floating formats supported by the row kernels."""
    if dtype not in (f16, bf16, f32, f64):
        raise TypeError(f"unsupported sparse value type {dtype}")
    return card_types(dtype)[1]


class CsrArrays(NamedTuple):
    values: np.ndarray
    rows: int
    columns: int
    indptr: np.ndarray
    indices: np.ndarray


class EllArrays(NamedTuple):
    values: np.ndarray
    rows: int
    columns: int
    indices: np.ndarray
    width: int
    empty_strips_percent: u32 = u32(0)


class BsrArrays(NamedTuple):
    values: np.ndarray
    rows: int
    columns: int
    indptr: np.ndarray
    indices: np.ndarray
    block: int
    empty_strips_percent: u32 = u32(0)


class DenseArrays(NamedTuple):
    values: np.ndarray
    rows: int
    columns: int


class CooArrays(NamedTuple):
    values: np.ndarray
    rows: int
    columns: int
    row_indices: np.ndarray
    column_indices: np.ndarray
    lengths: np.ndarray


def _in_range(name: str, indices: np.ndarray, bound: int) -> np.ndarray:
    """`indices` as it is, once every entry is checked to lie in 0 to `bound - 1`: the uint32 cast would wrap an entry
    outside it, so it is refused by name with its value and position."""
    bad = np.flatnonzero((indices < 0) | (indices >= bound))
    if bad.size:
        at = int(bad[0])
        raise IndexError(f"{name} {int(indices[at])} at position {at} is outside 0 to {bound - 1}")
    return indices


def _checked_csr(a: CsrArrays) -> CsrArrays:
    """`a` once its structure is checked: indptr has rows + 1 entries that never decrease and run from 0 to the stored
    count, and each column index lies in 0 to columns - 1. Refused by name with the bad value and its position."""
    if a.indptr.size != a.rows + 1:
        raise IndexError(f"indptr has {a.indptr.size} entries for {a.rows} rows, and it needs {a.rows + 1}")
    pointers = a.indptr.astype(np.int64)
    decreasing = np.flatnonzero(np.diff(pointers) < 0)
    if decreasing.size:
        row = int(decreasing[0])
        raise IndexError(f"indptr decreases at row {row}: {pointers[row]} then {pointers[row + 1]}")
    if pointers[0] != 0 or pointers[-1] != a.indices.size:
        raise IndexError(
            f"indptr runs from {pointers[0]} to {pointers[-1]}, but {a.indices.size} entries are stored: it must run "
            "from 0 to the stored count"
        )
    _in_range("column index", a.indices.astype(np.int64), a.columns)
    return a


def _matching_groups(keys: np.ndarray, lengths: np.ndarray, longest: int, peers: int) -> bool:
    """Check stored columns without padding variable-length rows."""
    if keys.size == lengths.size * longest:
        groups = keys.reshape(-1, peers, longest)
        return bool(np.all(groups[:, 1:] == groups[:, :1]))
    widths = lengths.reshape(-1, peers)
    if np.any(widths[:, 1:] != widths[:, :1]):
        return False
    start = 0
    for length in widths[:, 0].tolist():
        stop = start + peers * length
        if length and not np.array_equal(keys[start : stop - length], keys[start + length : stop]):
            return False
        start = stop
    return True


def _common_rows(keys: np.ndarray, lengths: np.ndarray, longest: int, side: int = 1) -> u32:
    """Prefer eight matching rows and retain four-row reuse where available."""
    rows = lengths.size * side
    for height in (8, 4):
        aligned = side < height and height % side == 0 and rows % height == 0
        if longest and aligned and _matching_groups(keys, lengths, longest, height // side):
            return u32(height)
    return u32(side)


def _ell_common_rows(a: EllArrays) -> u32:
    """Compare interleaved ELL slots, including padding."""
    for height in (8, 4):
        if a.rows and a.width and not a.rows % height:
            groups = a.indices.reshape(a.width, -1, height)
            if np.all(groups[:, :, 1:] == groups[:, :, :1]):
                return u32(height)
    return u32(1)


def _tile_side(keys: np.ndarray, shared: u32, rows: int, width: int, block: int = 1) -> u32:
    """Find complete aligned runs in rows already known to share eight at a time."""
    if int(shared) != 8 or not rows or not width or block >= 8 or keys.size != rows * width:
        return u32(0)
    representatives = keys.reshape(rows, width)[:: 8 // block]
    for side in (16, 8):
        run = side // block
        if rows % run or width % run:
            continue
        if side == 16 and not np.array_equal(representatives[::2], representatives[1::2]):
            continue
        groups = representatives[:: side // 8].reshape(-1, run)
        if np.any(groups[:, 0] % run):
            continue
        if np.all(groups == groups[:, :1] + np.arange(run, dtype=np.uint32)):
            return u32(side)
    return u32(0)


def _disjoint_percent(keys: np.ndarray, shared: u32, rows: int, columns: int, width: int, block: int = 1) -> u32:
    """Estimate disjoint 16-row tile pairs per 64 columns from stored keys."""
    panels = (columns + 63) // 64
    if (
        panels not in (2, 3)
        or rows < SUPPORT_ROWS
        or rows % 16
        or int(shared) < 8
        or 16 % block
        or not width
        or keys.size != rows // block * width
    ):
        return u32(UNKNOWN_PERCENT)
    tiles = rows // 16
    groups = keys.reshape(rows // block, width)[:: max(1, 8 // block)]
    bins = groups.reshape(tiles, -1).astype(np.uint32, copy=False) // (16 // block)
    masks = np.bitwise_or.reduce(1 << bins, axis=1)
    kinds = np.arange(16)
    disjoint = (kinds[:, None] & kinds) == 0
    skips = 0
    for panel in range(panels):
        counts = np.bincount((masks >> (4 * panel)) & 15, minlength=16).astype(np.int64, copy=False)
        counts[15] = 0
        skips += int(counts @ disjoint @ counts + counts[0])
    return u32(100 * skips // (panels * tiles * (tiles + 1)))


def _support(dense: np.ndarray) -> np.ndarray:
    """Mark stored entries before conversion. Both signs of floating zero are absent."""
    if dense.dtype.isnative and dense.dtype.name in ("float16", "bfloat16"):
        return (dense.view(np.uint16) & 0x7FFF) != 0
    return dense != 0


def _columns(keep: np.ndarray) -> np.ndarray:
    """Select columns in logical row order even when the input is strided."""
    return np.broadcast_to(np.arange(keep.shape[1], dtype=np.uint32), keep.shape)[keep]


def _pointers(keep: np.ndarray) -> np.ndarray:
    if keep.size > 2**32 - 1 and np.count_nonzero(keep) > 2**32 - 1:
        raise OverflowError("Packed offsets exceed 32 bits")
    lengths = keep.sum(axis=1, dtype=np.uint32)
    pointers = np.empty(len(lengths) + 1, np.uint32)
    pointers[0] = 0
    np.cumsum(lengths, out=pointers[1:])
    return pointers


def csr_arrays(dense: np.ndarray, dtype: type[fp] = f32) -> CsrArrays:
    """Boolean indexing already visits each row in sorted column order."""
    rows, columns = dense.shape
    keep = _support(dense)
    values = dense[keep].astype(_storage_dtype(dtype), copy=False)
    return CsrArrays(values, rows, columns, _pointers(keep), _columns(keep))


def ell_arrays(dense: np.ndarray, dtype: type[fp] = f32) -> EllArrays:
    """Pad rows with zeros, then interleave them by slot."""
    rows, columns = dense.shape
    keep = _support(dense)
    lengths = keep.sum(axis=1, dtype=np.uint32)
    width = max(1, int(lengths.max(initial=0)))
    indices = np.zeros((rows, width), np.uint32)
    values = np.zeros((rows, width), _storage_dtype(dtype))
    filled = np.arange(width) < lengths[:, None]
    indices[filled] = _columns(keep)
    values[filled] = dense[keep]
    packed = values.T.ravel()
    empty = _empty_strips(packed, 1, int(lengths.sum()) if dense.dtype == packed.dtype else None)
    return EllArrays(packed, rows, columns, indices.T.ravel(), width, empty)


def _live_strips(keep: np.ndarray, width: int) -> np.ndarray:
    """Check contiguous groups of Boolean bytes with one integer comparison."""
    keep = np.ascontiguousarray(keep)
    if width in (2, 4, 8):
        return keep.view(np.dtype(f"u{width}")) != 0
    if width == 16:
        bits = keep.view(np.uint64)
        return (bits[..., ::2] | bits[..., 1::2]) != 0
    return keep.reshape(*keep.shape[:-1], keep.shape[-1] // width, width).any(axis=-1)


def bsr_arrays(dense: np.ndarray, block: int, dtype: type[fp] = f32) -> BsrArrays:
    """Keep nonempty square tiles in row order, including the holes in each tile."""
    rows, columns = dense.shape
    if block <= 0 or rows % block or columns % block:
        raise ValueError(f"a {rows} by {columns} matrix does not divide into tiles of {block}")
    shape = rows // block, block, columns // block
    strips = _live_strips(_support(dense), block)
    keep = strips.reshape(shape).any(axis=1)
    indices = _columns(keep)
    if dense.dtype.hasobject:
        tiles = dense.reshape(*shape, block).transpose(0, 2, 1, 3)
        values = tiles[keep].ravel().astype(_storage_dtype(dtype))
    else:
        strip = np.dtype(f"V{block * dense.itemsize}")
        source = np.ascontiguousarray(dense).view(strip).reshape(shape)
        packed = np.empty((indices.size, block), strip)
        for i in range(block):
            packed[:, i] = source[:, i, :][keep]
        values = packed.view(dense.dtype).ravel().astype(_storage_dtype(dtype), copy=False)
    live = int(np.count_nonzero(strips)) if dense.dtype == values.dtype else None
    return BsrArrays(values, rows, columns, _pointers(keep), indices, block, _empty_strips(values, block, live))


def coo_arrays(dense: np.ndarray, dtype: type[fp] = f32) -> CooArrays:
    rows, columns = dense.shape
    keep = _support(dense)
    lengths = keep.sum(axis=1, dtype=np.intp)
    row_indices = np.repeat(np.arange(rows, dtype=np.uint32), lengths)
    values = dense[keep].astype(_storage_dtype(dtype), copy=False)
    return CooArrays(values, rows, columns, row_indices, _columns(keep), lengths)


def dense_arrays(dense: np.ndarray, dtype: type[fp] = f32) -> DenseArrays:
    """Every entry, row-major."""
    rows, columns = dense.shape
    return DenseArrays(dense.astype(_storage_dtype(dtype)).reshape(-1), rows, columns)


@overload
def floats(device: Device, array: np.ndarray) -> Vector[f32]: ...
@overload
def floats[F: fp](device: Device, array: np.ndarray, dtype: type[F]) -> Vector[F]: ...
def floats(device: Device, array: np.ndarray, dtype: type[fp] = f32) -> Vector:
    return device._upload(np.ascontiguousarray(array, dtype=_storage_dtype(dtype)))


def _indices(device: Device, array: np.ndarray) -> Vector[u32]:
    return device._upload(np.ascontiguousarray(array, dtype=np.uint32))


@overload
def csr(device: Device, dense: np.ndarray) -> Csr[f32]: ...
@overload
def csr[F: fp](device: Device, dense: np.ndarray, dtype: type[F]) -> Csr[F]: ...
def csr(device: Device, dense: np.ndarray, dtype: type[fp] = f32) -> Csr:
    return _upload_csr(device, csr_arrays(dense, dtype), dtype)


@overload
def csr_on(device: Device, a: CsrArrays) -> Csr[f32]: ...
@overload
def csr_on[F: fp](device: Device, a: CsrArrays, dtype: type[F]) -> Csr[F]: ...
def csr_on(device: Device, a: CsrArrays, dtype: type[fp] = f32) -> Csr:
    """The arrays of a matrix that was never dense, checked and then uploaded."""
    return _upload_csr(device, _checked_csr(a), dtype)


def _upload_csr[F: fp](device: Device, a: CsrArrays, dtype: type[F]) -> Csr[F]:
    lengths = np.diff(a.indptr)
    longest = int(lengths.max(initial=0))
    shared = _common_rows(a.indices, lengths, longest)
    return Csr(
        values=floats(device, a.values, dtype),
        rows=u32(a.rows),
        columns=u32(a.columns),
        indptr=_indices(device, a.indptr),
        indices=_indices(device, a.indices),
        longest=u32(longest),
        common_rows=shared,
        tile_side=_tile_side(a.indices, shared, a.rows, longest),
        disjoint_percent=_disjoint_percent(a.indices, shared, a.rows, a.columns, longest),
    )


def _empty_strips(values: np.ndarray, width: int, live: int | None) -> u32:
    """Fraction of all-zero horizontal strips in packed storage, in whole percent."""
    count = values.size // width
    if live is None:
        keep = _support(values)
        live = int(np.count_nonzero(keep if width == 1 else _live_strips(keep, width)))
    return u32(100 * (count - live) // max(1, count))


@overload
def ell(device: Device, dense: np.ndarray) -> Ell[f32]: ...
@overload
def ell[F: fp](device: Device, dense: np.ndarray, dtype: type[F]) -> Ell[F]: ...
def ell(device: Device, dense: np.ndarray, dtype: type[fp] = f32) -> Ell:
    a = ell_arrays(dense, dtype)
    shared = _ell_common_rows(a)
    keys = a.indices.reshape(a.width, a.rows).T
    return Ell(
        values=floats(device, a.values, dtype),
        rows=u32(a.rows),
        columns=u32(a.columns),
        indices=_indices(device, a.indices),
        width=u32(a.width),
        common_rows=shared,
        tile_side=_tile_side(keys, shared, a.rows, a.width),
        disjoint_percent=_disjoint_percent(keys, shared, a.rows, a.columns, a.width),
        empty_strips_percent=a.empty_strips_percent,
    )


@overload
def bsr(device: Device, dense: np.ndarray, block: int) -> Bsr[f32]: ...
@overload
def bsr[F: fp](device: Device, dense: np.ndarray, block: int, dtype: type[F]) -> Bsr[F]: ...
def bsr(device: Device, dense: np.ndarray, block: int, dtype: type[fp] = f32) -> Bsr:
    a = bsr_arrays(dense, block, dtype)
    lengths = np.diff(a.indptr)
    longest = int(lengths.max(initial=0))
    shared = _common_rows(a.indices, lengths, longest, a.block)
    return Bsr(
        values=floats(device, a.values, dtype),
        rows=u32(a.rows),
        columns=u32(a.columns),
        indptr=_indices(device, a.indptr),
        indices=_indices(device, a.indices),
        block=u32(a.block),
        longest=u32(longest * a.block),
        common_rows=shared,
        tile_side=_tile_side(a.indices, shared, lengths.size, longest, a.block),
        disjoint_percent=_disjoint_percent(a.indices, shared, a.rows, a.columns, longest, a.block),
        empty_strips_percent=a.empty_strips_percent,
    )


@overload
def coo(device: Device, dense: np.ndarray, *, ordered: Literal[False] = False) -> Coo[f32]: ...
@overload
def coo[F: fp](device: Device, dense: np.ndarray, dtype: type[F], *, ordered: Literal[False] = False) -> Coo[F]: ...
@overload
def coo(device: Device, dense: np.ndarray, *, ordered: Literal[True]) -> OrderedCoo[f32]: ...
@overload
def coo[F: fp](device: Device, dense: np.ndarray, dtype: type[F], *, ordered: Literal[True]) -> OrderedCoo[F]: ...
def coo(device: Device, dense: np.ndarray, dtype: type[fp] = f32, *, ordered: bool = False) -> Coo | OrderedCoo:
    """Keep the packer's row order in the type with ordered=True. Leave both index buffers unchanged."""
    a = coo_arrays(dense, dtype)
    longest = int(a.lengths.max(initial=0))
    layout = OrderedCoo if ordered else Coo
    shared = _common_rows(a.column_indices, a.lengths, longest)
    return layout(
        values=floats(device, a.values, dtype),
        rows=u32(a.rows),
        columns=u32(a.columns),
        row_indices=_indices(device, a.row_indices),
        column_indices=_indices(device, a.column_indices),
        longest=u32(longest),
        common_rows=shared,
        tile_side=_tile_side(a.column_indices, shared, a.rows, longest),
        disjoint_percent=_disjoint_percent(a.column_indices, shared, a.rows, a.columns, longest),
    )


@overload
def dense(device: Device, matrix: np.ndarray) -> Dense[f32]: ...
@overload
def dense[F: fp](device: Device, matrix: np.ndarray, dtype: type[F]) -> Dense[F]: ...
def dense(device: Device, matrix: np.ndarray, dtype: type[fp] = f32) -> Dense:
    a = dense_arrays(matrix, dtype)
    return Dense(values=floats(device, a.values, dtype), rows=u32(a.rows), columns=u32(a.columns))
