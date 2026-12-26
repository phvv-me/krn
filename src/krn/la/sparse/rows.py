from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Literal as L

from ... import (
    Matrix,
    T,
    Tile,
    Vector,
    block,
    items,
    kernel,
    math,
    shared_array,
    static_assert,
    storage,
    struct,
    target,
    warp,
    zeros,
)
from ...frontend.tensor import Tensor, row_call
from ...lang.staging import stage_columns
from ...types import Idx, f32, fp, i64, u32, u64
from ..collectives import reduce_scatter_sum, striped_sum


@storage("rows", "columns")
@struct
class Rows[F: fp](ABC):
    """A matrix stored by rows."""

    values: Vector[F]
    rows: u32
    columns: u32

    def __matmul__(self, other: Tensor | Rows) -> Tensor:
        return row_call()(self, other)

    @abstractmethod
    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        """Yield columns and values starting at first and advancing by step."""


@struct
class PackedRows[F: fp](Rows[F]):
    """Rows with an addressable slot for each stored value."""

    def row(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, F]]:
        """Yield columns and values, including padding."""
        for column, slot in self.slots(i, first, step):
            yield column, self.values[slot]

    def keeps(self, slot: Idx) -> bool:
        """Whether the value at `slot` is not a stored zero."""
        return self.values[slot] != 0.0

    def warp_slots(self, i: i64, first: u32, step: u32, cooperate) -> Iterator[tuple[Idx, Idx]]:
        """Traverse one row shared by the whole warp."""
        yield from self.slots(i, first, step)

    def warp_span(self, i: i64, cooperate) -> tuple[i64, i64]:
        """Find a row shared by all lanes in a warp."""
        return self.span(i)

    @abstractmethod
    def span(self, i: i64 | int) -> tuple[i64, i64]:
        """Return the half-open range of cursors for one row."""

    @abstractmethod
    def locate(self, i: i64 | int, cursor: i64 | int) -> tuple[i64, i64]:
        """Return the column and the position in the value buffer at one cursor of a row's span."""

    def peer_span(self, i: i64 | int, first: i64, begin: i64, end: i64):
        """Find a neighboring row and check whether it has the first row's length."""
        start, stop = self.span(i)
        return start, stop - start == end - begin

    @abstractmethod
    def slots(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, Idx]]:
        """Yield columns and physical positions in the packed value buffer."""


@struct
class Csr[F: fp](PackedRows[F]):
    """Compressed sparse row: the entries of a row are next to each other, from `indptr[row]` on."""

    indptr: Vector[u32]
    indices: Vector[u32]
    longest: u32 = u32(0)
    common_rows: u32 = u32(1)
    tile_side: u32 = u32(0)

    def span(self, i: i64 | int) -> tuple[i64, i64]:
        """Half-open cursor range for random access within a packed row."""
        return i64(self.indptr[i]), i64(self.indptr[i + 1])

    def locate(self, i: i64 | int, cursor: i64 | int) -> tuple[i64, i64]:
        """Logical column and physical value index at a valid cursor."""
        return i64(self.indices[cursor]), i64(cursor)

    def slots(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, Idx]]:
        for k in range(self.indptr[i] + first, self.indptr[i + 1], step):
            yield self.indices[k], k


@struct
class Ell[F: fp](PackedRows[F]):
    """Ellpack: every row padded to `width` entries (value 0), stored column-major so neighboring rows are neighbors."""

    indices: Vector[u32]
    width: u32
    common_rows: u32 = u32(1)
    empty_strips_percent: u32 = u32(0)
    tile_side: u32 = u32(0)

    def storage_parameters(self) -> dict[str, int]:
        return {"width": int(self.width)}

    def span(self, i: i64 | int) -> tuple[i64, i64]:
        return i64(0), i64(self.width)

    def locate(self, i: i64 | int, cursor: i64 | int) -> tuple[i64, i64]:
        slot = cursor * i64(self.rows) + i
        return i64(self.indices[slot]), slot

    def slots(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, Idx]]:
        for k in range(first, self.width, step):
            slot = k * self.rows + u32(i)
            yield self.indices[slot], slot


@struct
class Bsr[F: fp](PackedRows[F]):
    """Blocked CSR: dense `block` by `block` tiles (row-major inside), and one column index per tile, not per entry."""

    indptr: Vector[u32]
    indices: Vector[u32]
    block: u32
    longest: u32 = u32(0)
    common_rows: u32 = u32(1)
    empty_strips_percent: u32 = u32(0)
    tile_side: u32 = u32(0)

    def storage_parameters(self) -> dict[str, int]:
        return {"block": int(self.block)}

    def span(self, i: i64 | int) -> tuple[i64, i64]:
        side = self.block if self.block != 0 else u32(1)
        row = u32(i) // side
        return i64(self.indptr[row]) * i64(side), i64(self.indptr[row + 1]) * i64(side)

    def locate(self, i: i64 | int, cursor: i64 | int) -> tuple[i64, i64]:
        side = self.block if self.block != 0 else u32(1)
        tile, column = u32(cursor) // side, u32(cursor) % side
        slot = (i64(tile) * i64(side) + i64(u32(i) % side)) * i64(side) + i64(column)
        return i64(self.indices[tile] * side + column), slot

    def slots(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, Idx]]:
        side = self.block if self.block != 0 else u32(1)
        block_row, inside = u32(i) // side, u32(i) % side
        start = self.indptr[block_row]
        for e in range(first, (self.indptr[block_row + 1] - start) * side, step):
            width = self.block if self.block != 0 else u32(1)
            tile = start + e // width
            column = self.indices[tile] * side + e % width
            yield (
                column,
                (tile * side + inside) * side + e % width,
            )


@struct
class Coo[F: fp](PackedRows[F]):
    """Coordinates sorted by row: one (row, column, value) triple per entry, and exact lower bounds of each row."""

    row_indices: Vector[u32]
    column_indices: Vector[u32]
    longest: u32 = u32(0)
    common_rows: u32 = u32(1)
    tile_side: u32 = u32(0)

    def boundary(self, row: i64 | int, pos: i64):
        """An exact lower bound in the sorted row vector, including empty rows."""
        size = i64(self.values.shape[0])
        if pos < 0 or pos > size:
            return False
        left = i64(self.row_indices[pos - 1]) < row if pos > 0 else True
        right = i64(self.row_indices[pos]) >= row if pos < size else True
        return left and right

    def peer_span(self, i: i64 | int, first: i64, begin: i64, end: i64):
        """Verify the projected range directly instead of repeating two binary searches."""
        width = end - begin
        start = begin + (i - first) * width
        return start, self.boundary(i, start) and self.boundary(i + 1, start + width)

    def warp_bound(self, row: i64, size: i64) -> i64:
        """Find a lower bound by searching 32 subranges per vote."""
        static_assert(target.warp_size == 32, "cooperative search needs 32 lanes")
        lo, hi = i64(0), size
        for _ in range(7):
            if lo < hi:
                stride = (hi - lo + 31) // 32
                last = lo + (i64(warp.lane()) + 1) * stride - 1
                below = i64(self.row_indices[last]) < row if last < hi else False
                lo = lo + i64(math.popc(u32(warp.ballot(below)))) * stride
                hi = min(hi, lo + stride - 1)
        return lo

    def bound(self, row: i64, cooperate=False) -> i64:
        lo, hi = i64(0), i64(self.values.shape[0])
        if row == 0:
            return lo
        if row == i64(self.rows):
            return hi
        width = i64(self.longest)
        if width > 0 and width * i64(self.rows) == hi:
            guess = width * row
            if self.boundary(row, guess):
                return guess
        if cooperate:
            return self.warp_bound(row, hi)
        for _ in range(32):
            if lo < hi:
                mid = lo + (hi - lo) // 2
                if i64(self.row_indices[mid]) < row:
                    lo = mid + 1
                else:
                    hi = mid
        return lo

    def warp_slots(self, i: i64, first: u32, step: u32, cooperate) -> Iterator[tuple[Idx, Idx]]:
        begin, end = self.warp_span(i, cooperate)
        for k in range(begin + i64(first), end, step):
            yield self.column_indices[k], k

    def warp_span(self, i: i64, cooperate) -> tuple[i64, i64]:
        return self.bound(i, cooperate), self.bound(i + 1, cooperate)

    def span(self, i: i64 | int) -> tuple[i64, i64]:
        row = i64(i)
        return self.bound(row), self.bound(row + 1)

    def locate(self, i: i64 | int, cursor: i64 | int) -> tuple[i64, i64]:
        return i64(self.column_indices[cursor]), i64(cursor)

    def slots(self, i: i64, first: u32 | int = 0, step: u32 | int = 1) -> Iterator[tuple[Idx, Idx]]:
        for k in range(self.bound(i) + i64(first), self.bound(i + 1), step):
            yield self.column_indices[k], k


def common_rows(matrix: Rows | None) -> int:
    """Read the packing hint without trusting the current contents of device buffers."""
    return int(matrix.common_rows) if isinstance(matrix, Csr | Coo | Ell | Bsr) else 1


def longest_row(matrix: Rows) -> int:
    """Physical slots in the longest packed row. Zero means empty or unknown, never a traversal limit."""
    if isinstance(matrix, Ell):
        return int(matrix.width)
    if isinstance(matrix, Csr | Bsr | Coo):
        return int(matrix.longest)
    return 0


@kernel
def pop_lane(live: u32) -> tuple[u32, u32]:
    """Return the lowest lane of a nonempty 32-bit ballot and the remaining votes."""
    rest = live & (live - 1)
    return u32(31) - math.clz(live ^ rest), rest


@kernel
def window_cursor(offset: i64, lane: u32, parts: int, chunk: int) -> i64:
    """Assign one upcoming slot per lane across interleaved warp partitions."""
    static_assert(target.warp_size == 32 and 32 % chunk == 0, "a key window must divide a 32-lane warp")
    return offset + i64(lane // chunk) * parts * chunk + i64(lane % chunk)


@kernel
def spmm[A: fp, X: fp, Y: fp](a: Tensor[A, L[2], Rows[A]], b: Matrix[X], c: Matrix[Y]) -> None:
    """C = A B, a thread to an element of C. Each product is fused into the running sum, kept in `T.acc` of C's type."""
    for i, j in items(c):
        c[i, j] = 0.0
        total = c[i, j].to(T.acc(c.dtype))
        for k, v in a.representation.row(i):
            total = math.fma(v.to(T.acc(c.dtype)), b[k, j].to(T.acc(c.dtype)), total)
        c[i, j] = total


@kernel
def fold_columns(value: f32, parts: int) -> f32:
    """Fold disjoint warp partials into the matching lanes of warp zero."""
    static_assert(parts > 0, "a reduction needs at least one warp")
    scratch = shared_array(f32, parts * target.warp_size)
    tid = block.thread_rank()
    scratch[tid] = value
    block.sync()
    if tid < target.warp_size:
        for other in range(1, parts):
            value += scratch[other * target.warp_size + tid]
    return value


@kernel
def spmm_lanes[A: fp, X: fp, Y: fp](
    a: PackedRows[A], b: Matrix[X], c: Matrix[Y], width: int, rows: int = 1, cooperate=False, scatter=False
) -> None:
    """Reduce one short output vector per interleaved row."""
    lane_vectors((a, b, c), width, rows, 1, cooperate, scatter)


@kernel
def spmm_paired_lanes[A: fp, X: fp, Y: fp](
    a: PackedRows[A], b: Matrix[X], c: Matrix[Y], width: int, rows: int, cooperate=False, scatter=False
) -> None:
    """Read two adjacent columns per key across a pair of lanes."""
    lane_vectors((a, b, c), width, rows, 2, cooperate, scatter)


@kernel
def lane_vectors[A: fp, X: fp, Y: fp](
    operands: tuple[PackedRows[A], Matrix[X], Matrix[Y]],
    width: int,
    rows: int,
    columns: int,
    cooperate: bool,
    scatter: bool,
) -> None:
    """Interleave independent row and column sums within a warp."""
    a, b, c = operands
    static_assert(width > 0 and rows > 0 and columns > 0 and width % columns == 0, "invalid vector partition")
    static_assert(not cooperate or rows == 1, "cooperative row search requires one row per warp")
    stride = rows * columns
    lane = block.thread_rank() % target.warp_size
    group = block.index().x * (block.num_threads() // target.warp_size) + block.thread_rank() // target.warp_size
    row = i64(group) * rows + i64(lane % rows)
    column = lane // rows % columns
    state = [f32(0) for _ in range(width // columns)]
    if row < c.shape[0]:
        for key, slot in a.warp_slots(row, lane // stride, u32(target.warp_size // stride), cooperate):
            value = a.values[slot]
            state = [
                math.fma(value.to(f32), b[key, column + i * columns].to(f32), state[i]) for i in range(width // columns)
            ]
    if scatter:
        total = reduce_scatter_sum(state, width // columns, stride)
        owner = lane // stride
        if owner < width // columns and row < c.shape[0]:
            c[row, column + owner * columns] = total
    else:
        for i, partial in enumerate(state):
            total = striped_sum(partial, stride)
            if lane < stride and row < c.shape[0]:
                c[row, column + i * columns] = total


@kernel
def checked_span[F: fp](
    mask: PackedRows[F], first: i64, height: int, side: int, parts: int, cooperate=False, chunk: int = 1
) -> tuple[i64, i64, bool]:
    """Locate the first row once and check the ordered keys before sharing its span."""
    begin, end = mask.warp_span(first, cooperate)
    if side >= height:
        return begin, end, True
    stride = side
    peers = height // stride
    static_assert(parts * target.warp_size % peers == 0, "threads must split evenly across rows")
    thread = block.thread_rank()
    row = first + i64(thread % peers) * stride
    start, same = mask.peer_span(row, first, begin, end)
    length = end - begin if same else i64(0)
    static_assert(chunk > 0, "each lane must verify at least one key")
    lanes = parts * target.warp_size // peers
    delta = i64(thread // peers) * (stride * chunk)
    for tile in range(delta, length, lanes * stride * chunk):
        for j in [n for n in range(chunk)]:
            i = tile if chunk == 1 else min(tile + i64(j * stride), length - stride)
            key, _slot = mask.locate(first, begin + i)
            other, _pos = mask.locate(row, start + i)
            same = (key == other) and same
    return begin, end, block.all(same)


@kernel
def group_slot(slot: i64, offset: int, length: i64, side: int, interleaved=False) -> i64:
    """Locate a peer's value for one common column."""
    stride = side
    return slot + offset if interleaved else slot + offset // stride * length * stride + offset % stride * stride


@kernel
def spmm_panel[A: fp, X: fp, Y: fp](
    a: PackedRows[A], b: Matrix[X], c: Matrix[Y], parts: int, stripes: int, cooperate=False, chains: int = 1
) -> None:
    """Share one sparse traversal across several warp-wide output stripes."""
    static_assert(parts > 0 and stripes > 0, "a panel needs warps and columns")
    static_assert(chains == 1 or chains == 4, "use a single or four-way sum")
    if chains == 4:
        four_sums(a, b, c, parts, stripes, cooperate)
    else:
        panel_row(a, b, c, i64(block.index().x), parts, stripes, cooperate)


@kernel
def four_sums[A: fp, X: fp, Y: fp](
    a: PackedRows[A], b: Matrix[X], c: Matrix[Y], parts: int, stripes: int, cooperate: bool
) -> None:
    """Interleave four independent dot products and merge pairs before the scalar tail."""
    row = i64(block.index().x)
    tid = block.thread_rank()
    part = tid // target.warp_size
    first = i64(block.index().y) * (stripes * target.warp_size) + i64(tid % target.warp_size)
    begin, end = a.warp_span(row, cooperate)
    columns = [min(first + i * target.warp_size, i64(c.shape[1]) - 1) for i in range(stripes)]
    state = [f32(0) for _ in range(stripes * 4)]
    stop = end - (end - begin) % (parts * 4)
    for pos in range(begin + i64(part), stop, parts * 4):
        entries = [a.locate(row, pos + i64(j * parts)) for j in range(4)]
        values = [a.values[slot].to(f32) for key, slot in entries]
        state = [
            math.fma(values[i // stripes], b[entries[i // stripes][0], columns[i % stripes]].to(f32), state[i])
            for i in range(stripes * 4)
        ]
    pairs = [state[i] + state[i + 2 * stripes] for i in range(2 * stripes)]
    sums = [pairs[i] + pairs[i + stripes] for i in range(stripes)]
    for pos in range(stop + i64(part), end, parts):
        key, slot = a.locate(row, pos)
        value = a.values[slot].to(f32)
        sums = [math.fma(value, b[key, columns[i]].to(f32), sums[i]) for i in range(stripes)]
    finish_panel(c, row, first, sums, parts, stripes, 1)


@kernel
def panel_row[A: fp, X: fp, Y: fp](
    a: PackedRows[A], b: Matrix[X], c: Matrix[Y], row: i64, parts: int, stripes: int, cooperate=False
) -> None:
    tid = block.thread_rank()
    lane = tid % target.warp_size
    part = tid // target.warp_size if parts > 1 else u32(0)
    first = i64(block.index().y) * (stripes * target.warp_size) + i64(lane)
    state = [f32(0) for _ in range(stripes)]
    for key, slot in a.warp_slots(row, part, u32(parts), cooperate):
        value = a.values[slot]
        state = [
            math.fma(value.to(f32), b[key, first + i * target.warp_size].to(f32), state[i])
            if first + i * target.warp_size < c.shape[1]
            else state[i]
            for i in range(stripes)
        ]
    if parts > 1:
        finish_panel(c, row, first, state, parts, stripes, 1)
    else:
        for i, total in enumerate(state):
            column = first + i * target.warp_size
            if column < c.shape[1]:
                c[row, column] = total


@kernel
def finish_panel[Y: fp](
    c: Matrix[Y],
    row: i64,
    first: i64,
    state: list[f32],
    parts: int,
    stripes: int,
    height: int,
    distribute=False,
) -> None:
    """Reduce a row-major panel with one block barrier."""
    lane = block.thread_rank() % target.warp_size
    part = block.thread_rank() // target.warp_size
    scratch = shared_array(f32, height * stripes * parts * target.warp_size)
    stage_columns(scratch, state)
    block.sync()
    if distribute:
        for offset in range(part, u32(height), u32(parts)):
            base = offset * stripes
            totals = [scratch[(base + i) * parts * target.warp_size + lane] for i in range(stripes)]
            for other in range(1, parts):
                totals = [
                    totals[i] + scratch[((base + i) * parts + other) * target.warp_size + lane] for i in range(stripes)
                ]
            for i, total in enumerate(totals):
                column = first + i * target.warp_size
                if column < c.shape[1]:
                    c[row + i64(offset), column] = total
    elif part == 0:
        for i, total in enumerate(state):
            for other in range(1, parts):
                total += scratch[(i * parts + other) * target.warp_size + lane]
            column = first + (i % stripes) * target.warp_size
            if column < c.shape[1]:
                c[row + i // stripes, column] = total


@kernel
def spmm_group[A: fp, X: fp, Y: fp](
    a: PackedRows[A],
    b: Matrix[X],
    c: Matrix[Y],
    parts: int,
    stripes: int,
    height: int,
    interleaved=False,
    side: int = 1,
    cooperate=False,
    clamp=False,
) -> None:
    """Share an RHS load only when the rows still have identical ordered columns."""
    static_assert(parts > 0 and stripes > 0 and height > 0, "a panel must be nonempty")
    row = i64(block.index().x) * height
    tid = block.thread_rank()
    first = i64(block.index().y) * (stripes * target.warp_size) + i64(tid % target.warp_size)
    static_assert(side > 0 and height % side == 0, "stored blocks must divide the shared group")
    begin, end, shared = checked_span(a, row, height, side, parts, cooperate)
    if shared:
        state = [f32(0) for _ in range(height * stripes)]
        columns = [first + i * target.warp_size for i in range(stripes)]
        if clamp:
            columns = [min(column, i64(c.shape[1]) - 1) for column in columns]
        for pos in range(begin + i64(tid // target.warp_size), end, parts):
            key, slot = a.locate(row, pos)
            if clamp:
                rhs = [b[key, column].to(f32) for column in columns]
            else:
                rhs = [b[key, column].to(f32) if column < c.shape[1] else f32(0) for column in columns]
            values = [a.values[group_slot(slot, i, end - begin, side, interleaved)].to(f32) for i in range(height)]
            state = [math.fma(values[i // stripes], rhs[i % stripes], state[i]) for i in range(height * stripes)]
        finish_panel(c, row, first, state, parts, stripes, height, True)
    else:
        for i in range(tid // target.warp_size, height, parts):
            panel_row(a, b, c, row + i64(i), 1, stripes, cooperate)


@kernel
def spmm_block_panel[A: fp, X: fp, Y: fp](
    a: Bsr[A],
    b: Matrix[X],
    c: Matrix[Y],
    side: int,
    parts: int,
    stripes: int,
    height: int,
    window: int = 1,
    spread=False,
) -> None:
    """Reuse a panel of B across rows of one stored block and split tiles across warps.

    `spread` loads each weight in one lane and broadcasts it to its warp."""
    static_assert(parts > 0 and stripes > 0 and height > 0, "a panel must be nonempty")
    static_assert(side > 0 and side % height == 0, "the row group must divide a block")
    row = i64(block.index().x) * height
    static_assert(window > 0 and side % window == 0, "the step must divide a block")
    group = row // side
    inside = row % side
    tid = block.thread_rank()
    lane = i64(tid % target.warp_size)
    first = i64(block.index().y) * (stripes * target.warp_size) + lane
    if spread:
        static_assert(height * window == target.warp_size, "one weight per lane")
    participants = warp.active_mask() if spread else u64(0)
    columns = [
        first + i * target.warp_size if first + i * target.warp_size < c.shape[1] else i64(0) for i in range(stripes)
    ]
    state = [f32(0) for _ in range(height * stripes)]
    for tile in range(i64(a.indptr[group]) + i64(tid // target.warp_size), i64(a.indptr[group + 1]), parts):
        start = (i64(tile) * side + inside) * side
        key = i64(a.indices[tile]) * side
        for base in range(side // window):
            weight = (
                a.values[start + lane // window * side + base * window + lane % window].to(f32) if spread else f32(0)
            )
            for j in [i for i in range(window)]:
                d = base * window + j
                if spread:
                    rhs = [b[key + d, columns[i]].to(f32) for i in range(stripes)]
                else:
                    rhs = [
                        b[key + d, first + i * target.warp_size].to(f32)
                        if first + i * target.warp_size < c.shape[1]
                        else f32(0)
                        for i in range(stripes)
                    ]
                if spread:
                    weights = [warp.shfl(weight, i * window + j, mask=participants) for i in range(height)]
                else:
                    weights = [a.values[start + i * side + d].to(f32) for i in range(height)]
                state = [math.fma(weights[i // stripes], rhs[i % stripes], state[i]) for i in range(height * stripes)]
    finish_panel(c, row, first, state, parts, stripes, height, height >= 8 or spread)


@kernel
def spmm_split[A: fp, X: fp, Y: fp](a: PackedRows[A], b: Matrix[X], c: Matrix[Y], parts: int) -> None:
    """A block covers one row and a warp of columns. Each warp takes a share of the stored slots."""
    static_assert(parts > 0, "a row needs at least one warp")
    row = i64(block.index().x)
    tid = block.thread_rank()
    lane = tid % target.warp_size
    column = i64(block.index().y * target.warp_size + lane)
    total = f32(0.0)
    if column < c.shape[1]:
        for key, value in a.row(row, tid // target.warp_size, u32(parts)):
            total = math.fma(value.to(f32), b[key, column].to(f32), total)
    total = fold_columns(total, parts)
    if tid < target.warp_size and column < c.shape[1]:
        c[row, column] = total


@kernel
def check_tiles[A: fp, V: fp](
    a: PackedRows[A],
    values: Matrix[V],
    keys: Matrix[u32],
    side: int,
    length: int,
    threads: int,
    reorder=False,
    transpose=False,
) -> None:
    """Verify aligned groups, optionally staging a full panel including clamped tail rows."""
    group = i64(block.index().x)
    first = group * side
    tid = i64(block.thread_rank())
    output_row = first + tid % side
    row = min(output_row, i64(a.rows) - 1)
    begin, end = a.span(row)
    base, stop = a.span(first)
    length_ok = end - begin == length and stop - base == length
    if not reorder:
        length_ok = length_ok and begin == row * length
    aligned = length_ok
    if length_ok:
        for j in range(tid // side, length, threads // side):
            origin, _slot = a.locate(first, base + (j // side) * side)
            key, slot = a.locate(row, begin + j)
            aligned = aligned and origin % side == 0 and key == origin + j % side
            if reorder:
                if transpose:
                    values[j, output_row] = a.values[slot]
                else:
                    values[output_row, j] = a.values[slot]
            if output_row == first and j % side == 0:
                keys[group, 1 + j // side] = u32(origin // side)
    use = block.all(aligned)
    if tid == 0:
        keys[group, 0] = u32(1) if use else u32(0)


@kernel
def _tile_tail[V: fp, X: fp, Y: fp](
    values: Matrix[V],
    keys: Matrix[u32] | Vector[u32],
    b: Matrix[X],
    out: Matrix[Y],
    first: i64,
    col: i64,
    begin: u32,
    end: u32,
    side: int,
    lanes: int,
    checked=False,
) -> None:
    """Pack adjacent rows into a warp and keep eight FMA chains per output."""
    for i in range(block.thread_rank(), u32(side * lanes), u32(target.warp_size)):
        inner = i64(i // u32(lanes))
        column = col + i64(i % u32(lanes))
        if column < out.shape[1]:
            sums = [f32(0) for _ in range(8)]
            for pos in range(begin, end):
                base = i64(pos) * side + inner
                key = i64(keys[first // side, 1 + pos] if checked else keys[pos]) * side
                for offset in [j * 8 for j in range(side // 8)]:
                    if checked:
                        weights = [values[first + inner, i64(pos) * side + offset + k] for k in range(8)]
                    else:
                        weights = [values[base, offset + k] for k in range(8)]
                    sums = [
                        math.fma(weights[k].to(f32), b[key + offset + k, column].to(f32), sums[k]) for k in range(8)
                    ]
            pairs = [sums[k] + sums[k + 4] for k in range(4)]
            total = (pairs[0] + pairs[2]) + (pairs[1] + pairs[3])
            out[first + inner, column] = total


@kernel
def spmm_checked_tiles[A: fp, V: fp, X: fp, Y: fp](
    a: PackedRows[A],
    values: Matrix[V],
    keys: Matrix[u32],
    b: Matrix[X],
    out: Matrix[Y],
    side: int,
    length: int,
    width: int,
    chains: int = 1,
    lanes: int = 8,
) -> None:
    """Accumulate verified tiles or traverse the original sparse rows independently."""
    group = i64(block.index().x)
    first = group * side
    col = i64(block.index().y) * width
    use = block.sum(keys[group, 0] if block.thread_rank() == 0 else u32(0))
    if use == 1:
        _tile_product(values, keys, b, out, first, col, u32(0), u32(length // side), side, width, chains, lanes, True)
    else:
        for offset in range(i64(block.thread_rank()), side * width, target.warp_size):
            row = first + offset // width
            column = col + offset % width
            if column < out.shape[1]:
                total = f32(0)
                for k, v in a.row(row):
                    total = math.fma(v.to(f32), b[k, column].to(f32), total)
                out[row, column] = total


@kernel
def _tile_sum[V: fp, X: fp](
    values: Matrix[V],
    keys: Matrix[u32] | Vector[u32],
    b: Matrix[X],
    first: i64,
    col: i64,
    begin: u32,
    end: u32,
    side: int,
    width: int,
    step: int,
    checked: bool,
) -> Tile[f32]:
    acc = zeros(f32, side, width)
    for pos in range(begin, end, u32(step)):
        base = i64(pos) * side
        key = i64(keys[first // side, 1 + pos] if checked else keys[pos]) * side
        if checked:
            acc = values[first : first + side, base : base + side].mma(b[key : key + side, col : col + width], acc)
        else:
            acc = values[base : base + side, :side].mma(b[key : key + side, col : col + width], acc)
    return acc


@kernel
def _tile_product[V: fp, X: fp, Y: fp](
    values: Matrix[V],
    keys: Matrix[u32] | Vector[u32],
    b: Matrix[X],
    out: Matrix[Y],
    first: i64,
    col: i64,
    begin: u32,
    end: u32,
    side: int,
    width: int,
    chains: int,
    lanes: int,
    checked=False,
) -> None:
    """Share the fragment reduction and edge order across stored and verified tiles."""
    if col + 8 <= out.shape[1]:
        if chains == 4:
            tiles = [
                _tile_sum(values, keys, b, first, col, begin + u32(i), end, side, width, chains, checked)
                for i in range(4)
            ]
            acc = (tiles[0] + tiles[2]) + (tiles[1] + tiles[3])
        else:
            acc = _tile_sum(values, keys, b, first, col, begin, end, side, width, 1, checked)
        out[first : first + side, col : col + width] = acc
    else:
        _tile_tail(values, keys, b, out, first, col, begin, end, side, lanes, checked)


@kernel
def spmm_tiles[F: fp](
    values: Matrix[F],
    pointers: Vector[u32],
    keys: Vector[u32],
    b: Matrix[F],
    out: Matrix[F],
    side: int,
    width: int,
    chains: int = 1,
    lanes: int = 8,
) -> None:
    """One group accumulates a panel of stored blocks in FP32 fragments."""
    row = i64(block.index().x)
    col = i64(block.index().y) * width
    first = row * side
    begin = block.sum(pointers[row] if block.thread_rank() == 0 else u32(0))
    end = block.sum(pointers[row + 1] if block.thread_rank() == 0 else u32(0))
    _tile_product(values, keys, b, out, first, col, begin, end, side, width, chains, lanes)


@kernel
def spmm_blocks(a: Bsr[f32], b: Matrix[f32], c: Matrix[f32], side: int) -> None:
    """Reuse a right-hand value for two adjacent rows of each stored block."""
    static_assert(side > 0 and side % 2 == 0, "paired rows need an even block side")
    for pair, j in items(c.shape[0] // 2, c.shape[1]):
        row = pair * 2
        group = row // side
        inside = u32(row % side)
        first, second = f32(0.0), f32(0.0)
        for tile in range(a.indptr[group], a.indptr[group + 1]):
            start = (u32(tile) * side + inside) * side
            col = a.indices[tile] * side
            for d in range(side):
                x = b[col + d, j]
                first = math.fma(a.values[start + d], x, first)
                second = math.fma(a.values[start + side + d], x, second)
        c[row, j] = first
        c[row + 1, j] = second
