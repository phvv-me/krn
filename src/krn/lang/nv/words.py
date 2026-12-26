"""Read four adjacent output columns with one naturally aligned word."""

from ... import Kernel, Matrix, Tensor, Vector, block, kernel, math, shared_array, static_assert, warp
from ...la.sparse.rows import PackedRows
from ...types import Integer, L, f32, fp, i64, u16, u32, u64
from ..staging import stage_columns
from .blocks import merge


@kernel
def feature_words[F: fp, I: Integer](
    words: Vector[u64], like: Tensor[F, L[4]], row: u32, tile: tuple[I, int, int], active: bool
) -> list[f32]:
    """Give each lane four consecutive half values per word, padding the last stripe."""
    lane, stripe, count = tile
    static_assert(count % 4 == 0, "each lane reads complete words")
    width = u32(like.shape[3]) // 4
    offsets = [u32(lane + j * stripe) for j in range(count // 4)]
    live_words = [
        words[row * width + col] if active and (i + 1 < count // 4 or col < width) else u64(0)
        for i, col in enumerate(offsets)
    ]
    return [math.bitcast(u16(live_words[i // 4] >> (i % 4 * 16)), like.dtype).to(f32) for i in range(count)]


@kernel
def add_word[F: fp](state: list[f32], value: f32, bits: u64, c: Matrix[F]) -> list[f32]:
    return [math.fma(value, math.bitcast(u16(bits >> (i * 16)), c.dtype).to(f32), state[i]) for i in range(4)]


@kernel
def store_words[F: fp](c: Matrix[F], row: i64, lane: u32, sums: list[f32]) -> None:
    for i, total in enumerate(sums):
        c[row, lane * 4 + i] = total


@kernel
def finish_words[F: fp](c: Matrix[F], row: i64, sums: list[f32], parts: int) -> None:
    tid = block.thread_rank()
    lane, part = tid % 32, tid // 32
    word = block.index().y * 32 + lane
    active = word * 4 < u32(c.shape[1])
    if parts == 1:
        if active and row < i64(c.shape[0]):
            store_words(c, row, word, sums)
    else:
        partial = shared_array(f32, parts * 128)
        stage_columns(partial, sums)
        block.sync()
        if active and part == 0:
            store_words(c, row, word, merge(partial, lane, parts))


@kernel
def spmm_words[F: fp](a: PackedRows[F], b: Vector[u64], c: Matrix[F], parts: int, window: int) -> None:
    static_assert(parts > 0 and window > 0, "empty row partition or key window")
    multiply(a, b, c, (parts, window), separate)


@kernel
def spmm_pairs[F: fp](a: PackedRows[F], b: Vector[u64], c: Matrix[F], parts: int, window: int) -> None:
    """Broadcast a 16-bit word offset and a half value together."""
    static_assert(parts > 0 and window > 0, "empty row partition or key window")
    multiply(a, b, c, (parts, window), paired)


@kernel
def spmm_keys[F: fp](a: PackedRows[F], b: Vector[u64], c: Matrix[F], parts: int, window: int) -> None:
    """Broadcast a 16-bit row index when its word offset would overflow."""
    static_assert(parts > 0 and window > 0, "empty row partition or key window")
    multiply(a, b, c, (parts, window), paired_key)


@kernel
def multiply[F: fp](
    a: PackedRows[F], b: Vector[u64], c: Matrix[F], shape: tuple[int, int], accumulate: Kernel[..., list[f32]]
) -> None:
    """Warps process independent rows or split one row into alternating 32-key groups."""
    parts, window = shape
    static_assert(parts == 1 or parts == 2 or parts == 4, "use one, two or four warps")
    static_assert(window > 0 and 32 % window == 0, "a group holds complete windows")
    tid = block.thread_rank()
    lane, rank = tid % 32, tid // 32
    height = block.num_threads() // (32 * parts)
    row = i64(block.index().x) * i64(height) + i64(rank // parts)
    part = rank % parts
    sums = [f32(0) for _ in range(4)]
    if row < i64(c.shape[0]):
        sums = gather_words(a, b, c, (row, lane, part, parts, window), accumulate)
    finish_words(c, row, sums, parts)


@kernel
def gather_words[F: fp](
    a: PackedRows[F],
    b: Vector[u64],
    c: Matrix[F],
    tile: tuple[i64, u32, u32, int, int],
    accumulate: Kernel[..., list[f32]],
) -> list[f32]:
    row, lane, part, parts, window = tile
    stride = u32(c.shape[1]) // 4
    column = min(block.index().y * 32 + lane, stride - 1)
    sums = [f32(0) for _ in range(4)]
    begin, end = a.span(row)
    stop = end - (end - begin) % (parts * 32)
    for pos in range(begin + i64(part) * 32, stop, parts * 32):
        key, slot = a.locate(row, pos + i64(lane))
        sums = accumulate(sums, b, c, (u32(key), a.values[slot], column, stride), window)
    for pos in range(stop + i64(part), end, parts):
        key, slot = a.locate(row, pos)
        sums = add_word(sums, a.values[slot].to(f32), b[u32(key) * stride + column], c)
    return sums


@kernel
def paired[F: fp](
    sums: list[f32], b: Vector[u64], c: Matrix[F], entry: tuple[u32, F, u32, u32], window: int
) -> list[f32]:
    key, item, column, stride = entry
    return paired_key(sums, b, c, (key * stride, item, column, u32(1)), window)


@kernel
def paired_key[F: fp](
    sums: list[f32], b: Vector[u64], c: Matrix[F], entry: tuple[u32, F, u32, u32], window: int
) -> list[f32]:
    key, item, column, stride = entry
    meta = (key << 16) | u32(math.bitcast(item, u16))
    for start in [i * window for i in range(32 // window)]:
        pairs = [warp.shfl(meta, start + j) for j in range(window)]
        words = [b[(pair >> 16) * stride + column] for pair in pairs]
        for j, pair in enumerate(pairs):
            value = math.bitcast(u16(pair), c.dtype).to(f32)
            sums = add_word(sums, value, words[j], c)
    return sums


@kernel
def separate[F: fp](
    sums: list[f32], b: Vector[u64], c: Matrix[F], entry: tuple[u32, F, u32, u32], window: int
) -> list[f32]:
    key, item, column, stride = entry
    offset = key * stride
    weight = item.to(f32)
    for start in [i * window for i in range(32 // window)]:
        words = [b[warp.shfl(offset, start + j) + column] for j in range(window)]
        for j in [k for k in range(window)]:
            sums = add_word(sums, warp.shfl(weight, start + j), words[j], c)
    return sums
