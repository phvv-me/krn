"""Dense attention by Metal's `matmul2d`: 16 query rows a block, which one SIMD-group holds in registers.

Q, K and V are read where they lie, and the scores, the softmax, the weights and the sums never leave the registers. A
weight is rounded once, to V's type, and the products add in float32. The device decides which elements of a tile a
lane holds, so the kernel asks it for their places. An M5 runs the products on its matrix cores.
"""

from ... import Tensor, block, kernel, math, thread, warp
from ...frontend.iteration import sum
from ...lang import apple
from ...types import L
from ...types.numbers.floating import bf16, f16, f32, fp
from ...types.numbers.integer import u32
from .constants import LINE, LN2, LOG2_E, LOWEST
from .row_merge import store_result

CORE_ROWS = 16


@kernel
def core_tiles[F: (f16, bf16, f32), O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    out: Tensor[O, L[4]],
    stats: Tensor[f32, L[5]] | None,
    scale: f32,
    lift: f32,
    parts: u32,
    across: u32,
    down: u32,
    along: u32,
    features: int,
    values: int,
    span: int,
    *,
    packed: bool,
    causal: bool,
) -> None:
    """Attend 16 query rows over every `parts`-th tile of `span` keys.

    The softmax is held in base 2 at the largest score so far. `lift` scales the weights by a power of two that keeps
    the small ones. `across`, `down` and `along` are the elements from one row of Q, K and V to the next, their widths
    in a `packed` call. Blocks lie in lines of LINE, since an M5 Ultra shares one long line unevenly: 1,250 blocks took
    503 us that way and 432 so (2026-12-23)."""
    columns = (values + CORE_ROWS - 1) // CORE_ROWS * CORE_ROWS
    if packed:
        across, down, along = u32(features), u32(features), u32(values)
    rows, keys = max(u32(q.shape[2]), u32(1)), u32(k.shape[2])
    heads, ranges = max(u32(q.shape[1]), 1), max(parts, 1)
    height, stride = (rows + CORE_ROWS - 1) // CORE_ROWS, ranges * u32(span)
    index = block.index().x + block.index().y * LINE
    place, others = index % height, index // height
    part, stack = others % ranges, others // ranges
    head, batch = stack % heads, stack // heads
    exists = batch < u32(q.shape[0])
    source = head * u32(k.shape[1]) // heads
    start = (height - 1 - place if causal else place) * CORE_ROWS
    high = min(rows - start, u32(CORE_ROWS))
    begin = part * u32(span)
    end = min(start + CORE_ROWS, keys) if causal else keys
    tiles = (end - begin + stride - 1) // stride if exists and begin < end else u32(0)
    like = f32(0).to(v.dtype)
    found_at = [each for j in range(span // 2) for each in apple.matmul2d_m16_place(like, j, span, features)]
    sums_at = [each for j in range(columns // 2) for each in apple.matmul2d_m16_place(like, j, columns, span)]
    slope = scale * f32(LOG2_E)
    peaks, masses = [f32(LOWEST), f32(LOWEST)], [f32(0), f32(0)]
    sums = [f32(0) for _ in range(columns // 2)]
    for i in range(tiles):
        first = begin + i * stride
        wide = min(keys - first, u32(span))
        found = apple.matmul2d_m16(
            q[batch, head, start, 0], k[batch, source, first, 0], (across, down), (high, wide), span, features
        )
        if first + u32(span) > (min(start, keys) if causal else keys):
            found = [
                each
                if found_at[2 * j + 1] < wide and (not causal or first + found_at[2 * j + 1] <= start + found_at[2 * j])
                else f32(-math.inf)
                for j, each in enumerate(found)
            ]
        tops = apple.matmul2d_m16_max_rows(found, like, span, features)
        nexts = [max(peaks[0], tops[0] * slope), max(peaks[1], tops[1] * slope)]
        decay = [apple.fast_exp2(peaks[0] - nexts[0]), apple.fast_exp2(peaks[1] - nexts[1])]
        peaks = [nexts[0], nexts[1]]
        bases = [lift - nexts[0], lift - nexts[1]]
        weights = [
            apple.fast_exp2(math.fma(each, slope, bases[1] if found_at[2 * j] >= 8 else bases[0]))
            for j, each in enumerate(found)
        ]
        totals = apple.matmul2d_m16_sum_rows(weights, like, span, features)
        masses = [masses[0] * decay[0] + totals[0], masses[1] * decay[1] + totals[1]]
        sums = [each * (decay[1] if sums_at[2 * j] >= 8 else decay[0]) for j, each in enumerate(sums)]
        held = [each.to(v.dtype) for each in weights]
        extents = (wide, u32(values))
        sums = apple.matmul2d_m16_add(sums, held, v[batch, source, first, 0], along, extents, columns, span)
    by = [f32(1), f32(1)] if stats is not None else [1.0 / masses[0], 1.0 / masses[1]]
    for side in range(2):
        row = start + sums_at[0] % 8 + 8 * side
        if exists and row < rows:
            if stats is not None and sums_at[1] == 0:
                stats[batch, head, row, part, 0] = peaks[side] * f32(LN2)
                stats[batch, head, row, part, 1] = masses[side]
            for j in range(columns // 2):
                column = sums_at[2 * j + 1]
                if (sums_at[2 * j] >= 8) == (side == 1) and (columns == values or column < u32(values)):
                    out[batch, head, row * ranges + part, column] = sums[j] * by[side]
    if causal and stats is None:
        block.sync()
        if exists and warp.any(math.isnan(sum(sums))):
            for i in range(u32(columns // 2)):
                slot = thread.index().x + 32 * i
                row, column = start + slot // u32(columns), slot % u32(columns)
                if row < rows and column < u32(values):
                    value = out[batch, head, row, column].to(f32)
                    store_result(q, k, v, out, batch, head, row, column, scale, value, causal)
