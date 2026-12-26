"""Cooperative gathers of stored rows into dense panels."""

from ... import T, Vector, atomic, block, cg, kernel, math, shared_array, static_assert
from ...types import fp
from .rows import PackedRows


@kernel
def _ordered_sum(total: T.f32, values: Vector[T.f32], mask: T.u32) -> T.f32:
    for _ in range(math.popc(mask)):
        total += values[math.ffs(mask) - 1]
        mask &= mask - 1
    return total


@kernel
def gather_panel[F: fp](
    rows: PackedRows[F], row: T.i64, first: T.i64, width: int, cooperate: bool, striped=False
) -> tuple[T.f32, T.f32]:
    """Gather a row interval in storage order, assigning 64 columns per 32 threads."""
    static_assert(width == 32 or (width > 0 and width % 64 == 0), "one half or whole 64-column panels")
    lane = block.thread_rank()
    column = lane + (lane // 32) * 32 if width > 64 else lane
    hits = shared_array(T.u32, width)
    values = shared_array(T.f32, 32)
    begin, end = rows.warp_span(row, cooperate)
    low, high = T.f32(0), T.f32(0)
    rounds = T.u32((end - begin + 31) // 32)
    if width > 64:
        cursor = begin + T.i64(lane)
        ordered = striped or end - begin <= width // 2
        key, slot = T.i64(-1), T.i64(0)
        if cursor < end:
            key, slot = rows.locate(row, cursor)
            if cursor > begin:
                previous, _ = rows.locate(row, cursor - 1)
                ordered = ordered and previous < key
        if striped:
            for pos in range(cursor + width // 2, end, width // 2):
                current, _ = rows.locate(row, pos)
                previous, _ = rows.locate(row, pos - 1)
                ordered = ordered and previous < current
        if block.all(ordered):
            hits[lane] = 0
            block.sync()
            hits[lane + width // 2] = 0
            block.sync()
            if cursor < end and first <= key and key < first + width:
                hits[key - first] = math.bitcast(rows.values[slot].to(T.f32), T.u32)
            block.sync()
            if striped:
                count = T.u32((end - begin + width // 2 - 1) // (width // 2))
                passes = cg.this_thread_block().reduce(count, cg.greater)
                for step in range(1, passes):
                    pos = cursor + T.i64(step) * (width // 2)
                    if pos < end:
                        current, index = rows.locate(row, pos)
                        if first <= current and current < first + width:
                            hits[current - first] = math.bitcast(rows.values[index].to(T.f32), T.u32)
                    block.sync()
            low = math.bitcast(hits[column], T.f32)
            high = math.bitcast(hits[column + 32], T.f32)
            rounds = T.u32(0)
    batches = cg.this_thread_block().reduce(rounds, cg.greater)
    for batch in range(batches):
        hits[lane] = 0
        if width >= 64:
            block.sync()
            hits[lane + width // 2] = 0
        block.sync()
        cursor = begin + T.i64(batch) * 32 + T.i64(lane)
        if (width <= 64 or lane < 32) and cursor < end:
            key, slot = rows.locate(row, cursor)
            if first <= key and key < first + width:
                values[lane] = rows.values[slot].to(T.f32)
                atomic.or_(hits, key - first, T.u32(1) << lane)
        block.sync()
        low = _ordered_sum(low, values, hits[column])
        if width >= 64:
            high = _ordered_sum(high, values, hits[column + 32])
        block.sync()
    return low, high
