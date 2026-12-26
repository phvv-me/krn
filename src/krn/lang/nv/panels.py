"""Multiply eight packed rows by gathering dense keys into transposed warp fragments."""

from ... import Kernel, Matrix, Vector, block, kernel, shared_array, static_assert
from ...la.sparse.rows import Bsr, PackedRows, checked_span, group_slot, panel_row
from ...types import f32, fp, i64, u32, u64
from ..staging import stage_columns
from .blocks import merge
from .fragments import word
from .instructions import movmatrix
from .words import add_word, store_words

HALF_MASK = 0xFFFF


@kernel
def packed_word[F: fp](
    a: PackedRows[F], row: i64, start: i64, stop: i64, length: i64, side: int, interleaved: bool, offset: int
) -> u32:
    """Two weights from one sparse row. Zero the unused half of a final word."""
    tid = block.thread_rank()
    group, pair = i64(tid % 32 // 4), i64(2 * (tid % 4))
    cursor = start + pair
    stride = i64(a.rows) if interleaved else i64(1)
    first = cursor * stride + row if interleaved else cursor // side * (side * side) + cursor % side
    base = group_slot(first, group + offset, length, side, interleaved)
    bits = u32(0)
    if start + pair < stop:
        bits = word(a.values[base], a.values[base + (stride if cursor + 1 < stop else i64(0))])
        if start + pair + 1 >= stop:
            bits = bits & u32(HALF_MASK)
    return bits


@kernel
def dense_word[F: fp](b: Matrix[F] | Vector[u64], key: u32, column: u32, end: u32, valid: bool, packed: bool) -> u32:
    if packed:
        stride = (end + 1) // 4
        index = key * stride + min(column // 4, stride - 1)
        bits = u32(u64(b[index]) >> ((column % 4) * 16)) if valid else u32(0)
    else:
        bits = word(b[key, min(column, end)], b[key, min(column + 1, end)]) if valid else u32(0)
    return movmatrix(bits)


@kernel
def gather[F: fp](
    b: Matrix[F] | Vector[u64], keys: tuple[u32, u32], col: u32, end: u32, valid: tuple[bool, bool], packed: bool
) -> tuple[u32, u32, u32, u32]:
    first, last = keys
    low, high = valid
    return (
        dense_word(b, first, col, end, low, packed),
        dense_word(b, first, col + 8, end, low, packed),
        dense_word(b, last, col, end, high, packed),
        dense_word(b, last, col + 8, end, high, packed),
    )


@kernel
def block_key[F: fp](a: Bsr[F], cursor: i64, side: int) -> u32:
    """The key at a cursor of stored blocks, whose side is a constant here and a field in `Bsr.locate`."""
    return a.indices[cursor // side] * u32(side) + u32(cursor % side)


@kernel
def panel_key[F: fp](a: PackedRows[F], row: i64, cursor: i64, side: int) -> u32:
    """Read an unblocked key or expand a stored block index."""
    if side == 1:
        key, _ = a.locate(row, cursor)
        return u32(key)
    return block_key(a, cursor, side)


@kernel
def contract[F: fp](
    a: PackedRows[F],
    b: Matrix[F] | Vector[u64],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    span: tuple[i64, i64, i64],
    shape: tuple[int, int, int, bool],
    width: int,
    groups: int = 1,
    packed=False,
) -> list[f32]:
    row, begin, end = span
    side, parts, panels, interleaved = shape
    tid = block.thread_rank()
    group, pair = tid % 32 // 4, 2 * (tid % 4)
    column = block.index().y * (panels * 16) + pair
    limit = u32(width) - 1
    sums = [f32(0) for _ in range(4 * panels * groups)]
    for pos in range(begin + i64(tid // 32) * 16, end, parts * 16):
        weights = [
            (
                packed_word(a, row, pos, end, end - begin, side, interleaved, g * 8),
                packed_word(a, row, pos + 8, end, end - begin, side, interleaved, g * 8),
            )
            for g in range(groups)
        ]
        first = panel_key(a, row, min(pos + i64(group), end - 1), side)
        last = panel_key(a, row, min(pos + 8 + i64(group), end - 1), side)
        low, high = pos + i64(group) < end, pos + 8 + i64(group) < end
        rhs = [gather(b, (first, last), column + i * 16, limit, (low, high), packed) for i in range(panels)]
        updated = [
            product(
                rhs[i % panels],
                weights[i // panels],
                (sums[4 * i], sums[4 * i + 1], sums[4 * i + 2], sums[4 * i + 3]),
            )
            for i in range(panels * groups)
        ]
        sums = [updated[i // 4][i % 4] for i in range(4 * panels * groups)]
    return sums


@kernel
def write_panel[F: fp](c: Matrix[F], row: i64, col: i64, totals: list[f32]) -> None:
    for j, value in enumerate(totals):
        column = col + j // 2 * 8
        if column < u32(c.shape[1]):
            c[row + j % 2, column] = value


@kernel
def finish[F: fp](c: Matrix[F], row: i64, sums: list[f32], parts: int, panels: int) -> None:
    tid = block.thread_rank()
    lane, part = tid % 32, tid // 32
    first = block.index().y * (panels * 16) + lane // 4
    offset = row + i64(2 * (lane % 4))
    if parts == 1:
        for i in [j for j in range(panels)]:
            write_panel(c, offset, first + i * 16, [sums[4 * i + j] for j in range(4)])
    else:
        partial = shared_array(f32, parts * panels * 128)
        stage_columns(partial, sums)
        block.sync()
        for panel in range(part, u32(panels), parts):
            total = merge(partial, u32(panel) * (parts * 128) + lane, parts)
            write_panel(c, offset, first + u32(panel) * 16, total)


@kernel
def word_row[F: fp](a: PackedRows[F], b: Vector[u64], c: Matrix[F], row: i64, panels: int, cooperate: bool) -> None:
    """Reduce one unmatched row directly from the same aligned words."""
    static_assert(not cooperate, "partial warp fallback requires independent row boundaries")
    stride = u32(c.shape[1]) // 4
    start = block.index().y * (4 * panels)
    for lane in range(block.thread_rank() % 32, u32(panels * 4), u32(32)):
        column = u32(start + lane)
        if column < stride:
            sums = [f32(0) for _ in range(4)]
            for key, slot in a.warp_slots(row, u32(0), u32(1), cooperate):
                sums = add_word(sums, a.values[slot].to(f32), b[u32(key) * stride + column], c)
            store_words(c, row, column, sums)


@kernel
def eight_rows[F: fp](
    a: PackedRows[F],
    b: Matrix[F] | Vector[u64],
    c: Matrix[F],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    row: i64,
    shape: tuple[int, int, int, bool],
    cooperate=False,
    packed=False,
    chunk: int = 1,
) -> None:
    side, parts, panels, _ = shape
    begin, end, shared = checked_span(a, row, 8, side, parts, cooperate, chunk)
    if shared:
        sums = contract(a, b, product, (row, begin, end), shape, c.shape[1], 1, packed)
        finish(c, row, sums, parts, panels)
    else:
        for i in range(block.thread_rank() // 32, 8, parts):
            if packed:
                word_row(a, b, c, row + i64(i), panels, cooperate)
            else:
                panel_row(a, b, c, row + i64(i), 1, panels // 2, cooperate)


@kernel
def panel_shape(side: int, parts: int, panels: int, interleaved=False) -> tuple[int, int, int, bool]:
    static_assert(parts > 0 and panels > 0 and panels % 2 == 0, "fallback uses whole warp stripes")
    static_assert(side == 1 or side == 2 or side == 4 or side == 8, "stored blocks must divide eight rows")
    return side, parts, panels, interleaved


@kernel
def spmm_eight[F: fp](
    a: PackedRows[F],
    b: Matrix[F] | Vector[u64],
    c: Matrix[F],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    parts: int,
    panels: int,
    side: int = 1,
    cooperate=False,
    interleaved=False,
    packed=False,
) -> None:
    """Eight rows a block. `product` multiplies one pair of fragments in the operands' type."""
    shape = panel_shape(side, parts, panels, interleaved)
    eight_rows(a, b, c, product, i64(block.index().x) * 8, shape, cooperate, packed)


@kernel
def spmm_paired[F: fp](
    a: PackedRows[F],
    b: Matrix[F],
    c: Matrix[F],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    panels: int,
    side: int = 1,
    cooperate=False,
    interleaved=False,
    chunk: int = 1,
) -> None:
    """Reuse RHS fragments across two adjacent groups when their keys agree."""
    row = i64(block.index().x) * 16
    shape = panel_shape(side, 1, panels, interleaved)
    begin, end, shared = checked_span(a, row, 16, side, 1, cooperate, chunk)
    if shared:
        sums = contract(a, b, product, (row, begin, end), shape, c.shape[1], 2)
        for g in [0, 1]:
            finish(c, row + 8 * g, [sums[g * panels * 4 + j] for j in range(panels * 4)], 1, panels)
    else:
        for g in range(2):
            eight_rows(a, b, c, product, row + i64(g) * 8, shape, cooperate, False, chunk)
