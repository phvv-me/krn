"""Share one sparse row between two groups in a warp."""

from ... import Matrix, Vector, block, kernel, math, static_assert, warp
from ...la.sparse.rows import PackedRows
from ...types import f32, fp, i64, u16, u32, u64
from .words import add_word, store_words


@kernel
def half_step[F: fp](
    sums: list[f32], b: Vector[u64], c: Matrix[F], tile: tuple[u32, u32, u32], window: int
) -> list[f32]:
    """Broadcast one key per half warp and update two four-column strips."""
    meta, left, right = tile
    for start in [i * window for i in range(16 // window)]:
        pairs = [warp.shfl(meta, start + j, 16) for j in range(window)]
        lower = [b[(pair >> 16) + left] for pair in pairs]
        upper = [b[(pair >> 16) + right] for pair in pairs]
        for j, pair in enumerate(pairs):
            value = math.bitcast(u16(pair), c.dtype).to(f32)
            first = add_word([sums[i] for i in range(4)], value, lower[j], c)
            second = add_word([sums[4 + i] for i in range(4)], value, upper[j], c)
            sums = [*first, *second]
    return sums


@kernel
def packed_entry[F: fp](a: PackedRows[F], row: i64, pos: i64, stride: u32) -> u32:
    key, slot = a.locate(row, pos)
    return ((u32(key) * stride) << 16) | u32(math.bitcast(a.values[slot], u16))


@kernel
def halves[F: fp](
    a: PackedRows[F], b: Vector[u64], c: Matrix[F], tile: tuple[i64, u32, u32, i64, i64, int], window: int
) -> list[f32]:
    row, lane, stride, begin, stop, batches = tile
    left = min(lane % 16, stride - 1)
    right = min(left + 16, stride - 1)
    sums = [f32(0) for _ in range(8)]
    middle = stop - (stop - begin) % (32 * batches)
    for pos in range(begin, middle, 32 * batches):
        entries = [packed_entry(a, row, pos + i64(lane) + 32 * i, stride) for i in range(batches)]
        for meta in entries:
            sums = half_step(sums, b, c, (meta, left, right), window)
    for pos in range(middle, stop, 32):
        meta = packed_entry(a, row, pos + i64(lane), stride)
        sums = half_step(sums, b, c, (meta, left, right), window)
    local = [math.where(lane < 16, sums[i], sums[i + 4]) for i in range(4)]
    peer = [math.where(lane < 16, sums[i + 4], sums[i]) for i in range(4)]
    return [local[i] + warp.shfl_xor(peer[i], 16) for i in range(4)]


@kernel
def spmm_halves[F: fp](a: PackedRows[F], b: Vector[u64], c: Matrix[F], batches: int, window: int) -> None:
    """Split full groups across half warps, exchange four totals and finish the tail."""
    static_assert(batches > 0 and window > 0 and 16 % window == 0, "invalid shape")
    tid = block.thread_rank()
    row = i64(block.index().x) * i64(block.num_threads() // 32) + i64(tid // 32)
    if row < i64(c.shape[0]):
        lane = tid % 32
        stride = u32(c.shape[1]) // 4
        begin, end = a.span(row)
        stop = end - (end - begin) % 32
        results = halves(a, b, c, (row, lane, stride, begin, stop, batches), window)
        column = min(lane, stride - 1)
        for pos in range(stop, end):
            key, slot = a.locate(row, pos)
            results = add_word(results, a.values[slot].to(f32), b[u32(key) * stride + column], c)
        if lane < stride:
            store_words(c, row, lane, results)
