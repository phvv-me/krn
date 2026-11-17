"""Columns in the layout that libcudf and Arrow share, so a column can be handed to either without a copy.

A fixed width `Column[F]` is `values` and `valid`. A variable width `Lists[F]` adds `offsets` (`i32`, `rows + 1`
entries, absolute positions in `values`); strings are `Lists[u8]`. Validity is `u32` words, bit `row % 32` of word
`row // 32`, least significant bit first, 1 for a value that is not null. It is always allocated, all ones for the
rows of a column with no nulls, so a kernel never branches on its absence. A null value is undefined, and the
offsets of a null list are equal. Every host buffer has a positive multiple of 64 bytes of capacity, zero past the
logical size; kernels read `rows`, never the length of a buffer.
"""

from collections.abc import Callable, Sequence
from enum import StrEnum, auto
from typing import TYPE_CHECKING, overload

import numpy as np

from krn import Vector, atomic, cg, items, kernel, struct, tensor
from krn._internals.arithmetic import align_up, ceildiv
from krn.errors import PlacementError
from krn.runtime.api import Device, default_device
from krn.runtime.arguments import numpy_dtype
from krn.types import Scalar, f16, f32, f64, i8, i16, i32, i64, u1, u8, u16, u32, u64
from krn.types.numbers.floating import widens_to

if TYPE_CHECKING:  # strings.py builds on these columns, so its structs are named for the checker only
    from .strings import Documents, Strings, Unicode

type Argument = int | np.ndarray | Column | Lists | Strings | Documents | Unicode
type Launch = Callable[[str, int, list[Argument]], None]

ALIGNMENT = 64
FAN_IN = 64
CHUNK = 256


@kernel
def bit_mask(bit: u32) -> u32:
    """`1 << bit` as five constant shifts, because the sketch types a shift by `int` counts only."""
    mask = u32(1)
    for step in (16, 8, 4, 2, 1):
        if bit >= step:
            mask <<= step
            bit -= step
    return mask


@struct
class Column[F: Scalar]:
    values: Vector[F]
    valid: Vector[u32]
    rows: u32

    def is_valid(self, row: u32) -> u1:
        return u1((self.valid[row // 32] & bit_mask(row % 32)) != 0)


@struct
class Lists[F: Scalar](Column[F]):
    offsets: Vector[i32]


@struct
class Output[F: Scalar](Column[F]):
    """Distinct operand names avoid duplicate struct declarations without changing the layout."""


@struct
class Other[F: Scalar](Column[F]):
    pass


@struct
class Condition[F: Scalar](Column[F]):
    pass


@struct
class Partials[F: Scalar](Column[F]):
    pass


@struct
class ListsOutput[F: Scalar](Lists[F]):
    pass


def padded(array: np.ndarray) -> np.ndarray:
    """A copy of `array` in a buffer whose capacity is a positive multiple of 64 bytes, zero past `array`."""
    per_block = ALIGNMENT // array.itemsize
    buffer = np.zeros(max(per_block, align_up(array.size, per_block)), array.dtype)
    buffer[: array.size] = array
    return buffer


def empty(size: int, dtype: np.typing.DTypeLike) -> np.ndarray:
    """A zeroed buffer of `size` logical elements with the padded capacity."""
    return padded(np.zeros(size, dtype))


def validity_words(valid: np.ndarray) -> np.ndarray:
    """The `u32` validity words of a boolean array, padded; the bits past its length are zero."""
    return padded(np.packbits(valid, bitorder="little")).view("<u4").astype(np.uint32)


def validity_bits(words: np.ndarray, rows: int) -> np.ndarray:
    """The boolean array of the first `rows` validity bits."""
    return np.unpackbits(words.astype("<u4").view(np.uint8), bitorder="little", count=rows).astype(bool)


def offsets_array(lengths: np.ndarray) -> np.ndarray:
    """The `i32` offsets of rows with these lengths, `rows + 1` entries then the last offset up to the capacity."""
    total = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    if total[-1] > np.iinfo(np.int32).max:
        raise OverflowError("offsets are i32, so a child holds at most 2**31 - 1 values")
    offsets = padded(total.astype(np.int32))
    offsets[len(total) :] = total[-1]
    return offsets


@kernel
def mark(valid: Vector[u32], row: u32, flag: u1) -> None:
    if flag:
        atomic.or_(valid, row // 32, bit_mask(row % 32))
    else:
        atomic.and_(valid, row // 32, ~bit_mask(row % 32))


@kernel
def copy_range[A: Scalar, B: Scalar](src: Column[A], out: Output[B], start: u32, base: u32, count: u32) -> None:
    for item in items(count):
        i = item.to(u32)
        out.values[base + i] = src.values[start + i].to(out.values.dtype)
        mark(out.valid, base + i, src.is_valid(start + i))


@kernel
def gather_values[A: Scalar, B: Scalar](src: Column[A], index: Vector[i64], out: Output[B]) -> None:
    for item in items(out.rows):
        i = item.to(u32)
        good = False
        if index[i] >= 0:  # a negative row is a null: it is never converted to an index
            j = u64(index[i])
            if j < u64(src.rows):
                good = src.is_valid(u32(j))
                out.values[i] = src.values[j].to(out.values.dtype)
        mark(out.valid, i, good)


@kernel
def scatter_values[A: Scalar, I: Scalar, B: Scalar](src: Column[A], index: Vector[I], out: Output[B]) -> None:
    for item in items(src.rows):
        i = item.to(u32)
        j = u32(index[i])
        out.values[j] = src.values[i].to(out.values.dtype)
        mark(out.valid, j, src.is_valid(i))


@kernel
def fill_values[B: Scalar](out: Output[B], value: Vector[B], valid: u32, start: u32, count: u32) -> None:
    for item in items(count):
        i = item.to(u32)
        out.values[start + i] = value[0]
        mark(out.valid, start + i, valid != 0)


@kernel
def choose_values[C: Scalar, A: Scalar, B: Scalar, D: Scalar](
    cond: Condition[C], a: Column[A], b: Other[B], out: Output[D]
) -> None:
    for item in items(out.rows):
        i = item.to(u32)
        good = False
        if cond.is_valid(i):
            if cond.values[i] != 0:
                good = a.is_valid(i)
                out.values[i] = a.values[i].to(out.values.dtype)
            else:
                good = b.is_valid(i)
                out.values[i] = b.values[i].to(out.values.dtype)
        mark(out.valid, i, good)


@kernel
def null_flags[A: Scalar](src: Column[A], out: Output[u8]) -> None:
    for item in items(src.rows):
        i = item.to(u32)
        out.values[i] = u8(not src.is_valid(i))
        mark(out.valid, i, True)


@kernel
def replace_nulls[A: Scalar, B: Scalar](src: Column[A], value: Vector[B], out: Output[B]) -> None:
    for item in items(src.rows):
        i = item.to(u32)
        if src.is_valid(i):
            out.values[i] = src.values[i].to(out.values.dtype)
        else:
            out.values[i] = value[0]
        mark(out.valid, i, True)


@kernel
def strided_count(rows: u32, start: u32, stride: u32) -> u32:
    """How many of `start`, `start + stride`, ... lie below `rows`; `stride` is at least one."""
    return (rows - min(start, rows) + stride - 1) // stride


@kernel
def fold(src: Column, out: Column, j: u32, op) -> None:
    total = out.values[j]
    seen = False
    for k in range(strided_count(src.rows, j, out.rows)):
        i = j + k * out.rows
        if src.is_valid(i):
            v = src.values[i].to(out.values.dtype)
            total = op(total, v) if seen else v
            seen = True
    out.values[j] = total
    mark(out.valid, j, seen)


@kernel
def fold_sum[A: Scalar, B: Scalar](src: Column[A], out: Output[B]) -> None:
    for item in items(out.rows):
        j = item.to(u32)
        fold(src, out, j, cg.plus)


@kernel
def smaller(a, b):
    """Comparison selection also supports f16, which capture's min intrinsic currently refuses."""
    return a if a < b else b


@kernel
def larger(a, b):
    return a if a > b else b


@kernel
def fold_min[A: Scalar, B: Scalar](src: Column[A], out: Output[B]) -> None:
    for item in items(out.rows):
        j = item.to(u32)
        fold(src, out, j, smaller)


@kernel
def fold_max[A: Scalar, B: Scalar](src: Column[A], out: Output[B]) -> None:
    for item in items(out.rows):
        j = item.to(u32)
        fold(src, out, j, larger)


@kernel
def fold_count[A: Scalar](src: Column[A], out: Output[u64]) -> None:
    for item in items(out.rows):
        j = item.to(u32)
        total = u64(0)
        for k in range(strided_count(src.rows, j, out.rows)):
            if src.is_valid(j + k * out.rows):
                total += 1
        out.values[j] = total
        mark(out.valid, j, total != 0)


@kernel
def first_equal[A: Scalar](src: Column[A], value: Vector[A], out: Output[i64]) -> None:
    for item in items(out.rows):
        j = item.to(u32)
        first = i64(0)
        seen = False
        for k in range(strided_count(src.rows, j, out.rows)):
            i = j + k * out.rows
            if src.is_valid(i) and src.values[i] == value[0]:
                if not seen:
                    first = i64(i)
                seen = True
        out.values[j] = first
        mark(out.valid, j, seen)


@kernel
def scan_chunk(src: Column, out: Column, totals: Column, c: u32, chunk: u32, op) -> None:
    total = out.values[c * chunk]
    seen = False
    for i in range(c * chunk, min((c + 1) * chunk, src.rows)):
        good = src.is_valid(u32(i))
        if good:
            v = src.values[i].to(out.values.dtype)
            total = op(total, v) if seen else v
            seen = True
            out.values[i] = total
        mark(out.valid, u32(i), good)
    totals.values[c] = total
    mark(totals.valid, c, seen)


@kernel
def scan_sum[A: Scalar, B: Scalar](src: Column[A], out: Output[B], totals: Partials[B], chunk: u32) -> None:
    for item in items(totals.rows):
        c = item.to(u32)
        scan_chunk(src, out, totals, c, chunk, cg.plus)


@kernel
def scan_min[A: Scalar, B: Scalar](src: Column[A], out: Output[B], totals: Partials[B], chunk: u32) -> None:
    for item in items(totals.rows):
        c = item.to(u32)
        scan_chunk(src, out, totals, c, chunk, smaller)


@kernel
def scan_max[A: Scalar, B: Scalar](src: Column[A], out: Output[B], totals: Partials[B], chunk: u32) -> None:
    for item in items(totals.rows):
        c = item.to(u32)
        scan_chunk(src, out, totals, c, chunk, larger)


@kernel
def scan_offset(out: Column, prefix: Column, i: u32, chunk: u32, op) -> None:
    """A null chunk has no identity; look back to the last valid scanned total."""
    c = i // chunk
    if c > 0 and out.is_valid(i):
        previous = c - 1
        good = prefix.is_valid(previous)
        while previous > 0 and not good:
            previous -= 1
            good = prefix.is_valid(previous)
        if good:
            out.values[i] = op(prefix.values[previous], out.values[i])


@kernel
def scan_add_sum[B: Scalar](out: Output[B], prefix: Column[B], chunk: u32) -> None:
    for item in items(out.rows):
        i = item.to(u32)
        scan_offset(out, prefix, i, chunk, cg.plus)


@kernel
def scan_add_min[B: Scalar](out: Output[B], prefix: Column[B], chunk: u32) -> None:
    for item in items(out.rows):
        i = item.to(u32)
        scan_offset(out, prefix, i, chunk, smaller)


@kernel
def scan_add_max[B: Scalar](out: Output[B], prefix: Column[B], chunk: u32) -> None:
    for item in items(out.rows):
        i = item.to(u32)
        scan_offset(out, prefix, i, chunk, larger)


@kernel
def selected_flags[A: Scalar](mask: Column[A], out: Output[u32]) -> None:
    for item in items(mask.rows):
        i = item.to(u32)
        out.values[i] = u32(mask.is_valid(i) and mask.values[i] != 0)
        mark(out.valid, i, True)


@kernel
def valid_flags[A: Scalar](src: Column[A], out: Output[u32]) -> None:
    for item in items(src.rows):
        i = item.to(u32)
        out.values[i] = u32(src.is_valid(i))
        mark(out.valid, i, True)


@kernel
def selected_rows(flags: Column[u32], offsets: Vector[i32], index: Vector[i32]) -> None:
    for i in items(flags.rows):
        if flags.values[i] != 0:
            index[offsets[i]] = i32(i)


@kernel
def gather_lengths[A: Scalar](src: Lists[A], index: Vector[i64], lengths: Output[i32]) -> None:
    for item in items(lengths.rows):
        i = item.to(u32)
        length = i32(0)
        good = False
        if index[i] >= 0:  # a negative row is a null: it is never converted to an index
            j = u64(index[i])
            if j < u64(src.rows):
                good = src.is_valid(u32(j))
                if good:
                    length = src.offsets[j + 1] - src.offsets[j]
        lengths.values[i] = length
        mark(lengths.valid, i, True)


@kernel
def gather_lists[A: Scalar, B: Scalar](src: Lists[A], index: Vector[i64], out: ListsOutput[B]) -> None:
    """One thread per row; a warp per long row is deferred until measured."""
    for item in items(out.rows):
        i = item.to(u32)
        good = False
        if index[i] >= 0:  # a negative row is a null: it is never converted to an index
            j = u64(index[i])
            if j < u64(src.rows):
                good = src.is_valid(u32(j))
                if good:
                    start = src.offsets[j]
                    for k in range(src.offsets[j + 1] - start):
                        out.values[out.offsets[i] + k] = src.values[start + k].to(out.values.dtype)
        mark(out.valid, i, good)


@kernel
def copy_lists[A: Scalar, B: Scalar](
    src: Lists[A], out: ListsOutput[B], start: u32, count: u32, base_row: u32, base_value: i32
) -> None:
    """One thread per row, shifting offsets and converting child values; host supplies the final offset."""
    for item in items(count):
        i = item.to(u32)
        row = start + i
        begin = src.offsets[row]
        dest = base_value + begin - src.offsets[start]
        out.offsets[base_row + i] = dest
        for k in range(src.offsets[row + 1] - begin):
            out.values[dest + k] = src.values[begin + k].to(out.values.dtype)
        mark(out.valid, base_row + i, src.is_valid(row))


type Number = int | float | bool | np.number | np.bool_
type Values = Sequence[Number | None] | np.ndarray
type Arrays = Column | Lists

_TYPES = dict(
    zip(
        map(np.dtype, ("u1", "i1", "u2", "i2", "f2", "u4", "i4", "f4", "u8", "i8", "f8")),
        (u8, i8, u16, i16, f16, u32, i32, f32, u64, i64, f64),
        strict=True,
    )
)


def _dtype(dtype: np.typing.DTypeLike) -> np.dtype:
    result = np.dtype(dtype)
    if result.kind == "b":
        result = np.dtype("u1")
    if result not in _TYPES:
        raise TypeError(f"unsupported column dtype {result}")
    return result


def _dtype_of(c: Column | Lists) -> np.dtype:
    """The NumPy dtype of a column's values, read from the element type of their device tensor."""
    return numpy_dtype(c.values.dtype)


def common_type(*dtypes: np.typing.DTypeLike) -> np.dtype:
    """First lossless common dtype in the column ladder; incomparable types require an explicit cast."""
    sources = [_dtype(dtype) for dtype in dtypes]
    if not sources:
        raise ValueError("common_type needs at least one dtype")
    for dtype, scalar in _TYPES.items():
        if all(widens_to(_TYPES[source], scalar) for source in sources):
            return dtype
    raise TypeError(f"no lossless common type for {', '.join(map(str, sources))}; cast one explicitly")


def column_arrays(values: Values, dtype: np.typing.DTypeLike | None = None) -> Column:
    """Build a nullable column; bools use u8 storage and an all-null inferred column uses f64."""
    valid = np.array([v is not None for v in values], dtype=bool)
    inferred = (
        values.dtype if isinstance(values, np.ndarray) else np.asarray([v for v in values if v is not None]).dtype
    )
    if dtype is not None:
        inferred = dtype
    data = empty(len(values), _dtype(inferred))
    data[: len(values)] = np.asarray([0 if v is None else v for v in values], data.dtype)
    return Column(tensor(data), tensor(validity_words(valid)), u32(len(values)))


def column_values(c: Column) -> list[int | float | None]:
    """Read logical rows; the bytes of null values are undefined."""
    rows = int(c.rows)
    return [
        v.item() if good else None
        for v, good in zip(c.values.numpy()[:rows], validity_bits(c.valid.numpy(), rows), strict=True)
    ]


def device_of(c: Column | Lists) -> Device:
    """The device that holds a column's values: a helper allocates its intermediates there, beside its input."""
    return c.values.device


def new_column(rows: int, dtype: np.typing.DTypeLike, device: Device | None = None) -> Column:
    """Allocate zeroed values and all-null validity in the requested dtype, on `device` or the default device."""
    if rows < 0:
        raise ValueError("rows must be nonnegative")
    on = default_device() if device is None else device
    return Column(on._upload(empty(rows, _dtype(dtype))), on._upload(empty(ceildiv(rows, 32), np.uint32)), u32(rows))


def lists_arrays(rows: Sequence[Sequence[Number] | np.ndarray | None], dtype: np.typing.DTypeLike) -> Lists:
    """Build nullable lists with non-null children of dtype; null lists have equal adjacent offsets."""
    offsets = offsets_array(np.array([0 if row is None else len(row) for row in rows], np.int64))
    values = empty(int(offsets[len(rows)]), _dtype(dtype))
    values[: int(offsets[len(rows)])] = np.array([v for row in rows if row is not None for v in row], values.dtype)
    valid = validity_words(np.array([row is not None for row in rows], bool))
    return Lists(tensor(values), tensor(valid), u32(len(rows)), tensor(offsets))


def lists_values(c: Lists) -> list[list[int | float] | None]:
    """Read logical lists, preserving nulls and valid empty lists."""
    values, offsets = c.values.numpy(), c.offsets.numpy()
    return [
        values[offsets[i] : offsets[i + 1]].tolist() if good else None
        for i, good in enumerate(validity_bits(c.valid.numpy(), int(c.rows)))
    ]


def _new_lists(rows: int, dtype: np.typing.DTypeLike, offsets: np.ndarray, device: Device) -> Lists:
    """Zeroed child values and all-null validity for lists with these offsets, which the host has already computed."""
    values = empty(int(offsets[rows]), _dtype(dtype))
    return Lists(
        device._upload(values),
        device._upload(empty(ceildiv(rows, 32), np.uint32)),
        u32(rows),
        device._upload(offsets),
    )


def _run(launch: Launch, name: str, rows: int, *args: Argument | Arrays) -> None:
    if rows:
        launch(
            name,
            rows,
            list(args),
        )


def cast(launch: Launch, c: Column, dtype: np.typing.DTypeLike) -> Column:
    """Explicitly convert values, preserving nulls; float overflow to integers is undefined."""
    rows = int(c.rows)
    out = new_column(rows, dtype)
    _run(launch, "copy_range", rows, c, out, 0, 0, rows)
    return out


@overload
def slice_rows(launch: Launch, c: Column, start: int | None, stop: int | None) -> Column: ...
@overload
def slice_rows(launch: Launch, c: Lists, start: int | None, stop: int | None) -> Lists: ...
def slice_rows(launch: Launch, c: Arrays, start: int | None, stop: int | None) -> Arrays:
    """Clip Python slice bounds, preserving dtype and nulls."""
    first, last, _ = slice(start, stop).indices(int(c.rows))
    count = max(0, last - first)
    if isinstance(c, Lists):
        offsets = offsets_array(np.diff(c.offsets.numpy()[first : first + count + 1]))
        out_lists = _new_lists(count, _dtype_of(c), offsets, device_of(c))
        _run(launch, "copy_lists", count, c, out_lists, first, count, 0, 0)
        return out_lists
    out = new_column(count, _dtype_of(c))
    _run(launch, "copy_range", count, c, out, first, 0, count)
    return out


@overload
def head(launch: Launch, c: Column, count: int = 5) -> Column: ...
@overload
def head(launch: Launch, c: Lists, count: int = 5) -> Lists: ...
def head(launch: Launch, c: Arrays, count: int = 5) -> Arrays:
    """First count rows, preserving dtype and nulls; negative count omits trailing rows."""
    return slice_rows(launch, c, None, count)


@overload
def tail(launch: Launch, c: Column, count: int = 5) -> Column: ...
@overload
def tail(launch: Launch, c: Lists, count: int = 5) -> Lists: ...
def tail(launch: Launch, c: Arrays, count: int = 5) -> Arrays:
    """Last count rows, preserving dtype and nulls; negative count omits leading rows."""
    return slice_rows(launch, c, -count if count else int(c.rows), None)


@overload
def concatenate(launch: Launch, columns: Sequence[Column]) -> Column: ...
@overload
def concatenate(launch: Launch, columns: Sequence[Lists]) -> Lists: ...
def concatenate(launch: Launch, columns: Sequence[Arrays]) -> Arrays:
    """Append columns, preserving nulls and widening explicitly to their lossless common dtype."""
    dtype = common_type(*(_dtype_of(c) for c in columns))
    rows = sum(int(c.rows) for c in columns)
    if isinstance(columns[0], Lists):
        if not all(isinstance(c, Lists) for c in columns):
            raise TypeError("concatenate requires matching column layouts")
        offsets = offsets_array(
            np.concatenate([np.diff(c.offsets.numpy()[: int(c.rows) + 1]) for c in columns if isinstance(c, Lists)])
        )
        lists = _new_lists(rows, dtype, offsets, device_of(columns[0]))
        base_row, base_value = 0, 0
        for c in columns:
            if isinstance(c, Lists):
                count = int(c.rows)
                _run(launch, "copy_lists", count, c, lists, 0, count, base_row, base_value)
                base_row += count
                base_value += int(c.offsets.numpy()[count])
        return lists
    if not all(isinstance(c, Column) for c in columns):
        raise TypeError("concatenate requires matching column layouts")
    out = new_column(rows, dtype)
    base = 0
    for c in columns:
        count = int(c.rows)
        _run(launch, "copy_range", count, c, out, 0, base, count)
        base += count
    return out


def _indices(index: Sequence[int] | np.ndarray) -> np.ndarray:
    result = np.asarray(index) if len(index) else np.array([], dtype=np.int32)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise TypeError("indices must be a one-dimensional integer array")
    return result


def _rows(indices: np.ndarray) -> np.ndarray:
    """The row numbers as the i64 the gather kernels read. A row past i64's range is past every column, so it becomes
    -1, a null row, rather than a value that happens to wrap."""
    rows = np.full(indices.shape, -1, np.int64)
    fits = indices <= np.iinfo(np.int64).max
    rows[fits] = indices[fits]
    return rows


@overload
def gather(launch: Launch, c: Column, index: Sequence[int] | np.ndarray) -> Column: ...
@overload
def gather(launch: Launch, c: Lists, index: Sequence[int] | np.ndarray) -> Lists: ...
def gather(launch: Launch, c: Arrays, index: Sequence[int] | np.ndarray) -> Arrays:
    """Take rows in index order; negative, out-of-range and source-null rows yield nulls of the source dtype."""
    rows = _rows(_indices(index))
    if isinstance(c, Lists):
        lengths = new_column(len(rows), np.int32, device_of(c))
        _run(launch, "gather_lengths", len(rows), c, padded(rows), lengths)
        lists = _new_lists(len(rows), _dtype_of(c), exclusive_scan(launch, lengths), device_of(c))
        _run(launch, "gather_lists", len(rows), c, padded(rows), lists)
        return lists
    out = new_column(len(rows), _dtype_of(c), device_of(c))
    _run(launch, "gather_values", len(rows), c, padded(rows), out)
    return out


def scatter(launch: Launch, src: Column, index: Sequence[int] | np.ndarray, target: Column) -> Column:
    """Copy target then overwrite unique in-range indices, converting to target dtype and copying source validity."""
    indices = _indices(index)
    if len(indices) != int(src.rows) or np.any(indices < 0) or np.any(indices >= int(target.rows)):
        raise ValueError("scatter requires one in-range index per source row")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("scatter targets must be unique")
    out = cast(launch, target, _dtype_of(target))
    _run(launch, "scatter_values", len(indices), src, padded(indices), out)
    return out


def fill(launch: Launch, c: Column, value: Number | None, start: int = 0, stop: int | None = None) -> Column:
    """Copy and fill clipped rows in the column dtype; None clears validity."""
    out = cast(launch, c, _dtype_of(c))
    first, last, _ = slice(start, stop).indices(int(c.rows))
    _run(
        launch,
        "fill_values",
        max(0, last - first),
        out,
        padded(np.array([0 if value is None else value], _dtype_of(c))),
        int(value is not None),
        first,
        max(0, last - first),
    )
    return out


def _operand(value: Column | Number | None, rows: int, adopted: np.dtype | None) -> Column:
    """A column as it is; a scalar broadcast to a column. A Python literal adopts the dtype of the other operand."""
    match value:
        case Lists():
            raise TypeError("copy_if_else takes columns and Python numbers, not list columns")
        case Column():
            if int(value.rows) != rows:
                raise ValueError("operands must have equal row counts")
            return value
        case None | bool() | int() | float() if adopted is not None and not isinstance(value, np.generic):
            return column_arrays([value] * rows, adopted)
        case _:
            return column_arrays([value] * rows, None if value is None else np.asarray(value).dtype)


def copy_if_else(
    launch: Launch,
    cond: Column,
    a: Column | Number | None,
    b: Column | Number | None,
) -> Column:
    """Nonzero chooses a, zero b, null condition null; the result dtype is the lossless common dtype of a and b.

    A Python literal takes the dtype of the other operand (the weak literal rule); a numpy scalar keeps its own.
    """
    if _dtype_of(cond).kind not in "iu":
        raise TypeError("condition must have integer storage")
    left_dtype = _dtype_of(a) if isinstance(a, Column) else None
    right_dtype = _dtype_of(b) if isinstance(b, Column) else None
    rows = int(cond.rows)
    left, right = _operand(a, rows, right_dtype), _operand(b, rows, left_dtype)
    out = new_column(rows, common_type(_dtype_of(left), _dtype_of(right)))
    _run(launch, "choose_values", rows, cond, left, right, out)
    return out


def is_null(launch: Launch, c: Column) -> Column:
    """A never-null u8 column, one exactly where the input is null."""
    rows = int(c.rows)
    out = new_column(rows, np.uint8)
    _run(launch, "null_flags", rows, c, out)
    return out


def fill_null(launch: Launch, c: Column, value: Number) -> Column:
    """Replace nulls; Python scalars use the column dtype, numpy scalars choose a lossless common dtype."""
    dtype = common_type(_dtype_of(c), value.dtype) if isinstance(value, (np.number, np.bool_)) else _dtype_of(c)
    rows = int(c.rows)
    out = new_column(rows, dtype)
    _run(launch, "replace_nulls", rows, c, padded(np.array([value], dtype)), out)
    return out


class Reduction(StrEnum):
    SUM = auto()
    MIN = auto()
    MAX = auto()
    COUNT = auto()
    MEAN = auto()
    ANY = auto()
    ALL = auto()
    ARG_MIN = auto()
    ARG_MAX = auto()


class Scan(StrEnum):
    SUM = auto()
    MIN = auto()
    MAX = auto()


def _accumulator(dtype: np.dtype, acc: np.typing.DTypeLike | None) -> np.dtype:
    if acc is not None:
        return _dtype(acc)
    return np.dtype({"i": "i8", "u": "u8", "f": "f8" if dtype.itemsize == 8 else "f4"}[dtype.kind])


def _fold(launch: Launch, c: Column, name: str, dtype: np.dtype) -> Column:
    while True:
        rows = max(1, ceildiv(int(c.rows), FAN_IN))
        out = new_column(rows, dtype)
        _run(launch, name, rows, c, out)
        if rows == 1:
            return out
        c = out
        if name == "fold_count":
            name = "fold_sum"


def reduce(
    launch: Launch, c: Column, kind: Reduction, acc: np.typing.DTypeLike | None = None
) -> int | float | bool | None:
    """Skip nulls; sum/count/any/all of nothing are 0/0/False/True, other results None.

    Sum defaults to i64/u64 for integers and f32/f64 for floats; acc overrides it. Extrema and their first indices
    retain input precision. Mean divides sum by count in Python floats. Float extrema exclude NaNs.
    """
    if not int(c.rows):
        return {
            Reduction.SUM: 0,
            Reduction.COUNT: 0,
            Reduction.ANY: False,
            Reduction.ALL: True,
        }.get(kind)
    match kind:
        case Reduction.MEAN:
            count = reduce(launch, c, Reduction.COUNT)
            total = reduce(launch, c, Reduction.SUM, acc)
            return float(total) / int(count) if total is not None and count else None
        case Reduction.ANY | Reduction.ALL:
            if _dtype_of(c).kind != "u":
                raise TypeError(
                    "any and all are defined for bool (u8) and unsigned integer columns; cast or compare first"
                )
            value = reduce(launch, c, Reduction.MAX if kind is Reduction.ANY else Reduction.MIN)
            return bool(value) if value is not None else kind is Reduction.ALL
        case Reduction.ARG_MIN | Reduction.ARG_MAX:
            value = reduce(launch, c, Reduction.MIN if kind is Reduction.ARG_MIN else Reduction.MAX)
            if value is None:
                return None
            count = max(1, ceildiv(int(c.rows), FAN_IN))
            matches = new_column(count, np.int64)
            _run(launch, "first_equal", count, c, padded(np.array([value], _dtype_of(c))), matches)
            return reduce(launch, matches, Reduction.MIN)
        case Reduction.COUNT:
            name, dtype = "fold_count", np.dtype("u8")
        case Reduction.SUM:
            name, dtype = "fold_sum", _accumulator(_dtype_of(c), acc)
        case Reduction.MIN | Reduction.MAX:
            name, dtype = f"fold_{kind.value}", _dtype_of(c)
        case _:
            raise ValueError(f"unknown reduction {kind}")
    out = _fold(launch, c, name, dtype)
    if not out.valid.numpy()[0] & 1:
        return 0 if kind in (Reduction.SUM, Reduction.COUNT) else None
    return out.values.numpy()[0].item()


def null_count(launch: Launch, c: Column) -> int:
    """Number of null rows, computed by the shared non-null count reduction."""
    rows = int(c.rows)
    count = reduce(launch, c, Reduction.COUNT)
    return rows - int(count) if count is not None else rows


def scan(
    launch: Launch,
    c: Column,
    kind: Scan,
    acc: np.typing.DTypeLike | None = None,
    chunk: int = CHUNK,
) -> Column:
    """Inclusive scan skipping nulls and keeping their rows null; sum uses the reduction accumulator defaults.

    Min/max retain the input dtype. Three collective-free kernels recurse over chunk totals.
    """
    if chunk < 2:
        raise ValueError("chunk must be at least two")
    dtype = _accumulator(_dtype_of(c), acc) if kind is Scan.SUM else _dtype_of(c)
    rows = int(c.rows)
    chunks = ceildiv(rows, chunk)
    out = new_column(rows, dtype, device_of(c))
    totals = new_column(chunks, dtype, device_of(c))
    _run(launch, f"scan_{kind.value}", chunks, c, out, totals, chunk)
    if chunks > 1:
        prefix = scan(launch, totals, kind, dtype, chunk)
        _run(launch, f"scan_add_{kind.value}", rows, out, prefix, chunk)
    return out


def exclusive_scan(launch: Launch, lengths: Column | np.ndarray) -> np.ndarray:
    """Padded i32 offsets [0, inclusive lengths], using the shared scan; lengths are non-null and nonnegative."""
    c = column_arrays(lengths) if isinstance(lengths, np.ndarray) else lengths
    rows = int(c.rows)
    values = c.values.numpy()[:rows]
    if _dtype_of(c).kind not in "iu" or not validity_bits(c.valid.numpy(), rows).all() or np.any(values < 0):
        raise ValueError("lengths must be non-null nonnegative integers")
    if np.any(values > np.iinfo(np.int32).max):
        raise OverflowError("offsets are i32, so a child holds at most 2**31 - 1 values")
    totals = scan(launch, c, Scan.SUM, np.uint64).values.numpy()
    if rows and totals[rows - 1] > np.iinfo(np.int32).max:
        raise OverflowError("offsets are i32, so a child holds at most 2**31 - 1 values")
    offsets = empty(rows + 1, np.int32)
    offsets[1 : rows + 1] = totals[:rows]
    offsets[rows + 1 :] = offsets[rows]
    return offsets


def _selection(launch: Launch, c: Arrays, flags: Column) -> Arrays:
    rows = int(flags.rows)
    offsets = exclusive_scan(launch, flags)
    index = empty(int(offsets[rows]), np.int32)
    _run(launch, "selected_rows", rows, flags, offsets, index)
    return gather(launch, c, index[: int(offsets[rows])])


@overload
def apply_boolean_mask(launch: Launch, c: Column, mask: Column) -> Column: ...
@overload
def apply_boolean_mask(launch: Launch, c: Lists, mask: Column) -> Lists: ...
def apply_boolean_mask(launch: Launch, c: Arrays, mask: Column) -> Arrays:
    """Keep non-null nonzero mask rows in order, preserving source dtype and nulls."""
    rows = int(c.rows)
    if rows != int(mask.rows) or _dtype_of(mask).kind not in "iu":
        raise ValueError("mask must be an integer column with the same row count")
    device = device_of(c)
    if device_of(mask) is not device:
        raise PlacementError(
            f"the mask lives on {device_of(mask).adapter.name} and the values on {device.adapter.name}",
            "place both on one device: copy one with krn.tensor(x.numpy(), device=device)",
        )
    flags = new_column(rows, np.uint32, device)
    _run(launch, "selected_flags", rows, mask, flags)
    return _selection(launch, c, flags)


@overload
def drop_nulls(launch: Launch, c: Column) -> Column: ...
@overload
def drop_nulls(launch: Launch, c: Lists) -> Lists: ...
def drop_nulls(launch: Launch, c: Arrays) -> Arrays:
    """Keep valid rows in their original order and dtype."""
    rows = int(c.rows)
    flags = new_column(rows, np.uint32)
    _run(launch, "valid_flags", rows, c, flags)
    return _selection(launch, c, flags)
