"""Warp products of stored 8-row and 16-row single-precision tiles, 64 columns a block."""

from ... import Matrix, Vector, block, kernel, math, shared_array, static_assert
from ...la.sparse.rows import Bsr
from ...types import f32, u32, u64
from .instructions import cp_async, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group


@kernel
def stage_weights(a: Bsr[f32], left: Vector[f32], tile: u32, slot: int, side: int) -> None:
    """Issue the 16-byte copies of one stored tile into buffer `slot`."""
    lane = block.thread_rank()
    for i in range(side * side // 128):
        cp_async(
            left[slot * (side * side) + 4 * (lane + 32 * i)],
            a.values[tile * (side * side) + 4 * (lane + 32 * i)],
            16,
        )
    if lane < side * side % 128 // 4:
        cp_async(left[slot * (side * side) + 4 * lane], a.values[tile * (side * side) + 4 * lane], 16)


@kernel
def stage_rows(b: Matrix[f32], right: Vector[f32], first: u32, slot: int, shape: tuple[int, int]) -> None:
    """Issue the 16-byte copies of a tile's rows of B, from row `first` on, into buffer `slot`.

    `shape` is the tile's `side` and `pad`, the elements a staged row is longer by, so that it keeps its source's place
    in a 32-byte sector."""
    side, pad = shape
    lane = block.thread_rank()
    stride = 64 + pad
    vector = lane % 16
    column = block.index().y * 64 + vector * 4
    key = first + lane // 16
    target = lane // 16 * stride + vector * 4
    if column < b.shape[1]:
        for i in range(side // 2):
            cp_async(right[target + (slot * side + 2 * i) * stride], b[key + 2 * i, column], 16)
    else:
        for i in range(side // 2):
            cp_async(right[target + (slot * side + 2 * i) * stride], b[key + 2 * i, 0], 16, 0)


@kernel
def stage_tile(
    operands: tuple[Bsr[f32], Matrix[f32]],
    buffers: tuple[Vector[f32], Vector[f32]],
    tile: u32,
    slot: int,
    shape: tuple[int, int],
) -> None:
    """Issue one group of copies into buffer `slot`: a stored tile and its rows of B."""
    a, b = operands
    left, right = buffers
    stage_weights(a, left, tile, slot, shape[0])
    stage_rows(b, right, a.indices[tile] * shape[0], slot, shape)
    cp_async_commit_group()


@kernel
def await_tile(
    operands: tuple[Bsr[f32], Matrix[f32]],
    buffers: tuple[Vector[f32], Vector[f32]],
    span: tuple[u32, u32],
    slot: int,
    shape: tuple[int, int],
) -> None:
    """Wait for the tile before `following`, whose own copies go to buffer `slot` first if the row has it.

    `span` is `following` and the row's `end`."""
    following, end = span
    if following < end:
        stage_tile(operands, buffers, following, slot, shape)
        cp_async_wait_group(1)
    else:
        cp_async_wait_all()


@kernel
def tile_product(
    buffers: tuple[Vector[f32], Vector[f32]], sums: list[f32], slot: int, shape: tuple[int, int]
) -> list[f32]:
    """Add the tile staged in buffer `slot` to a lane's sums.

    A lane owns the rows of one parity by four adjacent columns. Each index is the lane's part plus a constant whose
    low bits the lane's part leaves clear, which is what lets the compiler join four loads into one of 16 bytes. A
    16-row tile then takes 48 loads where four columns 16 apart took 96, and 204 us against 221 for 10,000 features
    (RTX 5080, 2026-12-19). The loop over a tile's columns is unrolled for the same reason: left as a loop it joined
    loads in pairs."""
    left, right = buffers
    side, pad = shape
    lane = block.thread_rank()
    parity, own = lane // 16, lane % 16
    stride = 64 + pad
    for k in [t for t in range(side)]:
        rhs = [right[own * 4 + ((slot * side + k) * stride + i)] for i in range(4)]
        weights = [left[parity * side + (slot * side * side + 2 * r * side + k)] for r in range(side // 2)]
        sums = [math.fma(weights[j // 4], rhs[j % 4], sums[j]) for j in range(2 * side)]
    return sums


@kernel
def store_quads(c: Matrix[f32], sums: list[f32], side: int) -> None:
    """Store a lane's rows of four adjacent columns.

    A row of whole 16-byte vectors ends between two lanes' columns, so one test of a lane's first column guards all
    four."""
    lane = block.thread_rank()
    group = block.index().x
    column = block.index().y * 64 + lane % 16 * 4
    if column < c.shape[1]:
        for r in range(side // 2):
            for i in range(4):
                c[group * side + 2 * r + lane // 16, column + i] = sums[4 * r + i]


@kernel
def spmm_staged_f32(a: Bsr[f32], b: Matrix[f32], c: Matrix[f32], side: int, pad: int) -> None:
    """One warp a block copies each stored tile and its rows of B into shared memory, then multiplies.

    `pad` is 0 where a row of B is a whole number of 32-byte sectors and 4 where every other row starts half a sector
    in."""
    static_assert(side in (8, 16), "a warp holds a tile of 8 or 16 rows by 64 columns")
    static_assert(pad in (0, 4), "a staged row keeps its source's place in a sector")
    group = block.index().x
    left = shared_array(a.values.dtype, side * side)
    right = shared_array(b.dtype, side * (64 + pad))
    sums = [0.0 for _ in range(2 * side)]
    for tile in range(a.indptr[group], a.indptr[group + 1]):
        stage_tile((a, b), (left, right), tile, 0, (side, pad))
        cp_async_wait_all()
        sums = tile_product((left, right), sums, 0, (side, pad))
    store_quads(c, sums, side)


@kernel
def spmm_ahead_f32(a: Bsr[f32], b: Matrix[f32], c: Matrix[f32], side: int, pad: int) -> None:
    """As `spmm_staged_f32` with two buffers: the next tile's copies fly while this one multiplies.

    An 8-row tile waits on memory for most of its time, half the multiply-adds of a 16-row one for each byte of B: its
    warps stalled on global memory fell from 10.0 to 6.7 a cycle, and 200 features took 10.9 us against 13.8 (RTX 5080,
    2026-12-19). The second buffer halves the blocks a unit's shared memory holds, so the schedule picks it by grid."""
    static_assert(side in (8, 16), "a warp holds a tile of 8 or 16 rows by 64 columns")
    static_assert(pad in (0, 4), "a staged row keeps its source's place in a sector")
    group = block.index().x
    left = shared_array(a.values.dtype, 2 * side * side)
    right = shared_array(b.dtype, 2 * side * (64 + pad))
    sums = [0.0 for _ in range(2 * side)]
    begin, end = a.indptr[group], a.indptr[group + 1]
    if begin < end:
        stage_tile((a, b), (left, right), begin, 0, (side, pad))
    for tile in range(begin, end, 2):
        await_tile((a, b), (left, right), (tile + 1, end), 1, (side, pad))
        sums = tile_product((left, right), sums, 0, (side, pad))
        if tile + 1 < end:
            await_tile((a, b), (left, right), (tile + 2, end), 0, (side, pad))
            sums = tile_product((left, right), sums, 1, (side, pad))
    store_quads(c, sums, side)


@kernel
def spmm_direct_f32(a: Bsr[f32], words: Matrix[u64], out: Matrix[u64], side: int) -> None:
    """One warp a block reads its rows of B straight into registers and stages only the stored tile.

    A lane reads a word of two adjacent columns a row, and every lane reads the staged tile whole; `words` and `out`
    are the 8-byte views of B and C. With no copy of B through shared memory a block issues fewer instructions and
    waits on one copy a tile: 8-row tiles took 313 us against 359 staged for 10,000 features, and 44.4 against 42.2 for
    1,000, where every block is resident at once and the copies in flight hide more of the wait (RTX 5080,
    2026-12-19)."""
    static_assert(side in (8, 16), "a warp holds a tile of 8 or 16 rows by 64 columns")
    lane = block.thread_rank()
    group = block.index().x
    pair = block.index().y * 32 + lane
    column = min(pair, words.shape[1] - 1)
    left = shared_array(a.values.dtype, side * side)
    sums = [0.0 for _ in range(2 * side)]
    for tile in range(a.indptr[group], a.indptr[group + 1]):
        stage_weights(a, left, tile, 0, side)
        cp_async_commit_group()
        key = a.indices[tile] * side
        bits = [words[key + k, column] for k in range(side)]
        cp_async_wait_all()
        for k in [t for t in range(side)]:
            rhs = (math.bitcast(u32(bits[k]), f32), math.bitcast(u32(bits[k] >> 32), f32))
            sums = [math.fma(left[(j // 2) * side + k], rhs[j % 2], sums[j]) for j in range(2 * side)]
    if pair < words.shape[1]:
        for r in range(side):
            low, high = math.bitcast(sums[2 * r], u32), math.bitcast(sums[2 * r + 1], u32)
            out[group * side + r, pair] = u64(low) | (u64(high) << 32)
