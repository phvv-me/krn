"""Dense attention on an NVIDIA matrix unit (`mma.sync.m16n8k16`): 64 query rows a block and 16 a warp.

A warp keeps its rows of Q and of the result in registers. The block stages a tile of K and of V one tile ahead, so the
copies of a tile run while the last is multiplied. A weight is rounded once, to V's type.

Lane `l`, with `g = l // 4` and `t = l % 4`, holds rows `g` and `g + 8` of Q at features `2t`, `2t + 1` and 8 further,
and the same rows of the result at columns `2t` and `2t + 1` of every eight.
"""

from ... import Kernel, Tensor, Vector, block, kernel, math, shared_array, thread, warp
from ...frontend.iteration import sum
from ...lang import nv
from ...lang.nv.fragments import word
from ...types import L
from ...types.numbers.floating import f16, f32, fp
from ...types.numbers.integer import u16, u32
from .constants import LN2, LOG2_E, LOWEST
from .row_merge import store_result

BLOCK_ROWS = 64


@kernel
def along[F: fp](x: Tensor[F, L[4]], b: u32, h: u32, i: u32, j: u32) -> u32:
    """`x[b, h, i, j]` and the next of its row as one register word."""
    return word(x[b, h, i, j], x[b, h, i, j + 1])


@kernel
def rounded[F: fp](a: f32, b: f32, like: Tensor[F, L[4]]) -> u32:
    """`a` and `b` in the type of `like` as one register word."""
    return word(a.to(like.dtype), b.to(like.dtype))


@kernel
def rest[F: fp](a: f32, b: f32, like: Tensor[F, L[4]]) -> u32:
    """What rounding `a` and `b` to the type of `like` left, as one register word."""
    low, high = (a - a.to(like.dtype).to(f32)).to(like.dtype), (b - b.to(like.dtype).to(f32)).to(like.dtype)
    return word(low, high)


@kernel
def widened(words: tuple[u32, u32]) -> tuple[f32, f32, f32, f32]:
    """The four float16 values of two register words."""
    a, b = words
    return (
        math.bitcast(u16(a & 0xFFFF), f16).to(f32),
        math.bitcast(u16(a >> 16), f16).to(f32),
        math.bitcast(u16(b & 0xFFFF), f16).to(f32),
        math.bitcast(u16(b >> 16), f16).to(f32),
    )


@kernel
def row_max(x: f32) -> f32:
    """The largest `x` of the four lanes that hold one row."""
    pair = max(x, warp.shfl_xor(x, 1))
    return max(pair, warp.shfl_xor(pair, 2))


@kernel
def row_sum(x: f32) -> f32:
    """The sum of `x` over the four lanes that hold one row."""
    pair = x + warp.shfl_xor(x, 1)
    return pair + warp.shfl_xor(pair, 2)


@kernel
def placed(row: u32, vector: u32, vectors: int) -> u32:
    """Where a row's 16-byte vector starts in a staged tile, the rows rotated over the banks of shared memory."""
    turns = 8 if vectors % 8 == 0 else 4 if vectors % 4 == 0 else 2
    return (row * u32(vectors) + (vector ^ (row % u32(turns)))) * 8


@kernel
def stage[F: fp](
    tile: Vector[F], base: u32, x: Tensor[F, L[4]], b: u32, h: u32, first: u32, width: int, span: int
) -> None:
    """Start the block's copies of rows `first` to `first + span` of a head, a row past the last as zeros."""
    vectors = width // 8
    count = span * vectors
    for i in range((count + 127) // 128):
        copy = thread.index().x + u32(128 * i)
        if count % 128 == 0 or copy < u32(count):
            row, vector = copy // u32(vectors), copy % u32(vectors)
            at = base + placed(row, vector, vectors)
            if first + row < u32(x.shape[2]):
                nv.cp_async(tile[at], x[b, h, first + row, vector * 8], 16)
            else:
                nv.cp_async(tile[at], x[b, h, 0, vector * 8], 16, 0)
    nv.cp_async_commit_group()


@kernel
def key_scores[F: fp](
    query: list[u32], tile: Vector[F], base: u32, lane: u32, product: Kernel[..., tuple[f32, f32, f32, f32]], width: int
) -> tuple[f32, f32, f32, f32, f32, f32, f32, f32]:
    """A lane's two rows by 16 staged keys: its two keys of the first eight, then of the last."""
    z = f32(0)
    near, far = (z, z, z, z), (z, z, z, z)
    row = lane % 8 + 8 * (lane // 16)
    for i in range(width // 16):
        a, b, c, d = nv.ldmatrix_x4(tile[base + placed(row, u32(2 * i) + lane // 8 % 2, width // 8)])
        held = (query[4 * i], query[4 * i + 1], query[4 * i + 2], query[4 * i + 3])
        near, far = product(held, (a, b), near), product(held, (c, d), far)
    return (*near, *far)


@kernel
def register_tiles[F: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    out: Tensor[O, L[4]],
    stats: Tensor[f32, L[5]] | None,
    scale: f32,
    lift: f32,
    parts: u32,
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    features: int,
    columns: int,
    span: int,
    half=False,
    causal=False,
) -> None:
    """Attend 64 query rows over every `parts`-th tile of `span` keys.

    A softmax runs over the tiles in base 2 at the largest score so far. With `half` the unit adds a tile's products in
    float16, over weights that sum to 1 at most, and the tiles add in float32. Otherwise it adds in float32, and `lift`
    scales the weights by a power of two that keeps the small ones."""
    lane = thread.index().x % 32
    t = lane % 4
    rows, keys, heads, ranges = max(u32(q.shape[2]), 1), u32(k.shape[2]), max(u32(q.shape[1]), 1), max(parts, 1)
    height, stride = (rows + BLOCK_ROWS - 1) // BLOCK_ROWS, ranges * u32(span)
    place, others = block.index().x % height, block.index().x // height
    part, stack = others % ranges, others // ranges
    head, batch = stack % heads, stack // heads
    source = head * u32(k.shape[1]) // heads
    start = (height - 1 - place if causal else place) * BLOCK_ROWS
    top = start + thread.index().x // 32 * 16 + lane // 4
    low = top + 8
    key_tile, value_tile = shared_array(k.dtype, 2 * span * features), shared_array(v.dtype, 2 * span * columns)
    begin = part * u32(span)
    end = min(start + BLOCK_ROWS, keys) if causal else keys
    tiles = (end - begin + stride - 1) // stride if begin < end else u32(0)
    stage(key_tile, u32(0), k, batch, source, begin, features, span)
    stage(value_tile, u32(0), v, batch, source, begin, columns, span)
    near, far = min(top, rows - 1), min(low, rows - 1)
    query = [
        along(q, batch, head, near if i % 2 == 0 else far, 2 * t + u32(8 * (i // 2))) for i in range(features // 4)
    ]
    limits = (min(top + 1, keys), min(low + 1, keys)) if causal else (keys, keys)
    slope = scale * f32(LOG2_E)
    peaks, masses = [f32(LOWEST), f32(LOWEST)], [f32(0), f32(0)]
    sums = [f32(0) for _ in range(columns // 2)]
    for i in range(tiles):
        bank, first = i % 2, begin + i * stride
        nv.cp_async_wait_group(0)
        block.sync()
        if i + 1 < tiles:
            stage(key_tile, (1 - bank) * u32(span * features), k, batch, source, first + stride, features, span)
            stage(value_tile, (1 - bank) * u32(span * columns), v, batch, source, first + stride, columns, span)
        found = [
            each
            for j in range(span // 16)
            for each in key_scores(
                query, key_tile, bank * u32(span * features) + u32(16 * j * features), lane, product, features
            )
        ]
        if causal or first + u32(span) > keys:
            found = [
                each
                if first + 2 * t + u32(j // 8 * 16 + j // 4 % 2 * 8 + j % 2) < limits[j // 2 % 2]
                else f32(-math.inf)
                for j, each in enumerate(found)
            ]
        highs = [
            row_max(max([found[4 * j + 2 * side + n] for j in range(span // 8) for n in range(2)])) * slope
            for side in range(2)
        ]
        nexts = [max(peaks[0], highs[0]), max(peaks[1], highs[1])]
        decay = [nv.fast_exp2_ftz(peaks[0] - nexts[0]), nv.fast_exp2_ftz(peaks[1] - nexts[1])]
        peaks = [nexts[0], nexts[1]]
        bases = highs if half else [nexts[0] - lift, nexts[1] - lift]
        weights = [nv.fast_exp2_ftz(math.fma(each, slope, -bases[j // 2 % 2])) for j, each in enumerate(found)]
        totals = [
            row_sum(sum(weights[4 * j + 2 * side + n] for j in range(span // 8) for n in range(2))) for side in range(2)
        ]
        if half:
            totals = [max(totals[0], 1.0), max(totals[1], 1.0)]
            shares = [1.0 / totals[0], 1.0 / totals[1]]
            weights = [each * shares[j // 2 % 2] for j, each in enumerate(weights)]
            totals = [
                nv.fast_exp2_ftz(highs[0] - nexts[0]) * totals[0],
                nv.fast_exp2_ftz(highs[1] - nexts[1]) * totals[1],
            ]
        elif min(decay[0], decay[1]) < 1.0:
            sums = [each * decay[j // 2 % 2] for j, each in enumerate(sums)]
        masses = [masses[0] * decay[0] + totals[0], masses[1] * decay[1] + totals[1]]
        left = [rounded(weights[8 * j + n], weights[8 * j + n + 1], v) for j in range(span // 16) for n in (0, 2, 4, 6)]
        added = [u32(0) for _ in range(columns // 4 if half else 0)]
        for j in range(span // 16):
            held = (left[4 * j], left[4 * j + 1], left[4 * j + 2], left[4 * j + 3])
            base = bank * u32(span * columns) + u32(16 * j * columns)
            right = [
                each
                for n in range(columns // 16)
                for each in nv.ldmatrix_x4(
                    value_tile[base + placed(lane % 16, u32(2 * n) + lane // 16, columns // 8)], True
                )
            ]
            if half:
                added = [
                    each
                    for n in range(columns // 8)
                    for each in nv.mma_sync_m16n8k16_f16_f16(
                        held, (right[2 * n], right[2 * n + 1]), (added[2 * n], added[2 * n + 1])
                    )
                ]
            else:
                sums = [
                    each
                    for n in range(columns // 8)
                    for each in product(
                        held,
                        (right[2 * n], right[2 * n + 1]),
                        (sums[4 * n], sums[4 * n + 1], sums[4 * n + 2], sums[4 * n + 3]),
                    )
                ]
        if half:
            wide = [each for n in range(columns // 8) for each in widened((added[2 * n], added[2 * n + 1]))]
            sums = [math.fma(wide[j], totals[j // 2 % 2], each * decay[j // 2 % 2]) for j, each in enumerate(sums)]
    by = [f32(1), f32(1)] if stats is not None else [1.0 / masses[0], 1.0 / masses[1]]
    for side in range(2):
        row = top if side == 0 else low
        if row < rows:
            if stats is not None and t == 0:
                stats[batch, head, row, part, 0] = peaks[side] * f32(LN2)
                stats[batch, head, row, part, 1] = masses[side]
            for j in range(columns // 4):
                col = 2 * t + u32(j // 2 * 8 + j % 2)
                out[batch, head, row * ranges + part, col] = sums[j // 2 * 4 + 2 * side + j % 2] * by[side]
    if causal and stats is None and math.isnan(sum(sums)):
        for j in range(u32(columns // 2)):
            row, col = top + j % 2 * 8, 2 * t + j // 4 * 8 + j // 2 % 2
            if row < rows:
                store_result(q, k, v, out, batch, head, row, col, scale, out[batch, head, row, col].to(f32), causal)
