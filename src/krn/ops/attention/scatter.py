"""Distribute an FP32 score tile over the lanes that will normalize it."""

from ... import Tensor, block, kernel, math, static_assert, warp
from ...la.collectives import butterfly_steps, reduce_scatter_sum, striped_sum
from ...la.sparse.rows import PackedRows, checked_span, group_slot
from ...lang.guards import mark_guard
from ...types import Integer, L, f32, fp, i64, u32
from .sparse import fold_rows, key_tiles, unchanged, visible


@kernel
def features[F: fp, I: Integer](x: Tensor[F, L[4]], b: i64, h: i64, row: I, lane: u32, depth: int) -> list[f32]:
    return [
        x[b, h, row, lane + i * 32].to(f32) if i + 1 < depth or lane + i * 32 < x.shape[3] else f32(0)
        for i in range(depth)
    ]


@kernel
def dot_tile[F: fp](
    query: tuple[list[f32], ...],
    k: Tensor[F, L[4]],
    position: tuple[i64, i64, u32],
    key: u32,
    offset: u32,
    depth: int,
    height: int,
    count: int,
) -> list[f32]:
    """Accumulate one feature stripe of a query by key tile."""
    b, head, lane = position
    keys = [features(k, b, head, warp.shfl(key, offset + i), lane, depth) for i in range(count)]
    dots = [f32(0) for _ in range(height * count)]
    for d in [j for j in range(depth)]:
        dots = [math.fma(query[i % height][d], keys[i // height][d], dots[i]) for i in range(height * count)]
    return dots


@kernel
def shared_weights[F: fp](
    query: tuple[list[f32], ...],
    k: Tensor[F, L[4]],
    position: tuple[i64, i64, u32],
    key: u32,
    scale: f32,
    depth: int,
    height: int,
    count: int,
) -> tuple[list[f32], list[f32], list[f32]]:
    """Split the scores for a query across a strided group of lanes."""
    logits = [
        reduce_scatter_sum(dot_tile(query, k, position, key, j * count, depth, height, count), 32) * scale
        for j in range(height)
    ]
    peak = logits[0]
    for x in logits[1:]:
        peak = max(peak, x)
    for step in range(butterfly_steps(count)):
        peak = max(peak, warp.shfl_xor(peak, height << step))
    weights = [math.exp(x - peak) for x in logits]
    mass = f32(0)
    for w in weights:
        mass += w
    mass = striped_sum(mass, height)
    return weights, [warp.shfl(peak, i) for i in range(height)], [warp.shfl(mass, i) for i in range(height)]


@kernel
def weighted_step[F: fp](
    v: Tensor[F, L[4]],
    position: tuple[i64, i64, u32],
    key: u32,
    offset: u32,
    prob: list[f32],
    state: list[f32],
    height: int,
    columns: int,
) -> list[f32]:
    b, head, lane = position
    value = features(v, b, head, warp.shfl(key, offset), lane, columns)
    return [math.fma(prob[i // columns], value[i % columns], state[i]) for i in range(height * columns)]


@kernel
def scatter_rows[F: fp, M: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    heads_per_kv: int = 1,
    parts: int = 8,
    depth: int = 4,
    columns: int = 4,
    height: int = 8,
    side: int = 1,
    interleaved=False,
    marks=0,
    observe=False,
) -> None:
    """Reuse one warp of keys across adjacent queries with identical live support."""
    static_assert(parts > 0 and depth > 0 and columns > 0 and side > 0, "empty tile")
    static_assert(height % side == 0 or side % height == 0, "unaligned tile")
    b, h, first = i64(block.index().z), i64(block.index().y), i64(block.index().x) * height
    lane = block.thread_rank() % 32
    head = h // heads_per_kv
    begin, end, same = checked_span(mask, first, height, side, parts)
    key = u32(0)
    length = end - begin
    fits = length == parts * 32
    full = same and fits
    if full:
        col, slot = mask.locate(first, begin + i64(block.thread_rank()))
        key = u32(col)
        for i in [n for n in range(height)]:
            peer = group_slot(slot, i, length, side, interleaved)
            full = full and mask.values[peer] != 0.0
    ready = block.all(full)
    if observe:
        mark_guard(marks, ready)
        if not ready:
            mark_guard(marks, same, 1, 1)
            mark_guard(marks, fits, 1, 2)
    if not ready:
        for i in range(height):
            key_tiles(
                q,
                k,
                v,
                mask,
                out,
                scale,
                unchanged,
                visible,
                0,
                0,
                False,
                False,
                False,
                heads_per_kv,
                parts,
                4,
                depth,
                columns,
                height,
                i,
            )
            block.sync()
    else:
        query = [features(q, b, h, first + i, lane, depth) for i in range(height)]
        position, count = (b, head, lane), 32 // height
        weights, highs, masses = shared_weights(query, k, position, key, scale, depth, height, count)
        state = [f32(0) for _ in range(height * columns)]
        for j, w in enumerate(weights):
            for t in [i for i in range(count)]:
                prob = [warp.shfl(w, t * height + i) for i in range(height)]
                state = weighted_step(v, position, key, j * count + t, prob, state, height, columns)
        fold_rows(out, b, h, first, highs, masses, state, parts, columns, height)
