"""Stream wide queries together while each keeps its own softmax state."""

from ... import Kernel, Tensor, Vector, block, kernel, math, shared_array, static_assert, target, warp
from ...la.collectives import butterfly_steps, pairwise_sum
from ...la.sparse.rows import PackedRows, checked_span, group_slot
from ...lang.guards import mark_guard
from ...lang.staging import stage_columns
from ...types import L, f32, fp, i64, u1, u32
from .constants import LOWEST
from .stream import adjust, allowed, score_panels


@kernel
def accumulate_feature[F: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    position: tuple[i64, i64, i64, i64],
    keys: list[i64],
    partial: list[f32],
    d: i64,
    height: int,
    count: int,
) -> list[f32]:
    """Reuse each query and key feature across a rectangular tile of dot products."""
    b, h, head, first = position
    queries = [q[b, h, first + i, d].to(f32) for i in range(height)]
    features = [k[b, head, keys[j], d].to(f32) for j in range(count)]
    return [math.fma(queries[i % height], features[i // height], partial[i]) for i in range(height * count)]


@kernel
def streamed_dots[F: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    position: tuple[i64, i64, i64, i64],
    keys: list[i64],
    height: int,
    count: int,
    step: int,
) -> list[f32]:
    """Reduce a small query by key tile along the feature axis."""
    lane = block.thread_rank() % target.warp_size
    partial = [f32(0) for _ in range(height * count)]
    stride = target.warp_size * step
    groups = q.shape[3] // stride
    for group in range(groups):
        base = i64(group) * stride + i64(lane)
        for d in [base + i * target.warp_size for i in range(step)]:
            partial = accumulate_feature(q, k, position, keys, partial, d, height, count)
    for d in range(groups * stride + i64(lane), q.shape[3], target.warp_size):
        partial = accumulate_feature(q, k, position, keys, partial, d, height, count)
    return [warp.sum(x) for x in partial]


@kernel
def publish_rows(scratch: Vector[f32], values: list[f32], parts: int, height: int) -> None:
    """Publish one statistic per query and warp."""
    lane, part = block.thread_rank() % target.warp_size, block.thread_rank() // target.warp_size
    if lane < height:
        value = values[0]
        for i, x in enumerate(values):
            value = x if lane == i else value
        scratch[lane * parts + part] = value
    block.sync()


@kernel
def visible_rows[M: fp](
    mask: PackedRows[M],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    position: tuple[i64, i64, i64, i64],
    span: tuple[i64, i64],
    filters: tuple[bool, bool, bool],
    key: i64,
    slot: i64,
    height: int,
    side: int,
    interleaved: bool,
) -> u32:
    """One bit per query that admits this key."""
    filtered, _biased, triangular = filters
    b, h, _head, first = position
    begin, end = span
    bits = u32(0)
    for i in [row for row in range(height)]:
        peer = group_slot(slot, i, end - begin, side, interleaved)
        if allowed(mask, keep, mask_mod, (b, h, first + i, key, peer), (filtered, triangular)):
            bits |= u32(1 << i)
    return bits


@kernel
def modify_scores[B: fp](
    scale: f32,
    score_mod: Kernel[..., f32],
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    position: tuple[i64, i64, i64, i64],
    biased: bool,
    dots: list[f32],
    key: i64,
    live: u32,
    height: int,
) -> list[f32]:
    """Apply the modifier only to visible query and key pairs."""
    b, h, _head, first = position
    return [
        adjust(dots[i] * scale, bias, score_mod, b, h, first + i, key, biased)
        if live & u32(1 << i) != 0
        else f32(-math.inf)
        for i in range(height)
    ]


@kernel
def panel_scores[F: fp, M: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    mask: PackedRows[M],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    position: tuple[i64, i64, i64, i64],
    span: tuple[i64, i64],
    shared: tuple[Vector[f32], Vector[f32], Vector[f32], Vector[u32]],
    filters: tuple[bool, bool, bool],
    parts: int,
    height: int,
    step: int,
    side: int,
    interleaved=False,
    keys_per_step: int = 1,
    skip_empty: int = 0,
) -> tuple[list[f32], bool]:
    """Keep one score per lane and row, then publish weights and row masses."""
    _b, _h, _head, first = position
    begin, end = span
    peaks, masses, weights, indices = shared
    tid = block.thread_rank()
    lane, part = tid % target.warp_size, tid // target.warp_size
    high = [f32(LOWEST) for _ in range(height)]
    saved = [f32(-math.inf) for _ in range(height)]
    own = begin + i64(tid)
    static_assert(keys_per_step > 0 and target.warp_size % keys_per_step == 0, "invalid key step")
    index = u32(0)
    if keys_per_step > 1:
        slot, live = i64(0), u32(0)
        if own < end:
            key, slot = mask.locate(first, own)
            index = u32(key)
            if skip_empty != 0:
                live = visible_rows(mask, mask_mod, keep, position, span, filters, key, slot, height, side, interleaved)
        votes = u32(0)
        if skip_empty != 0:
            votes = u32(warp.ballot(live != 0))
        for j in range(0, target.warp_size, keys_per_step):
            if skip_empty != 0:
                active = (votes >> j) & ((1 << keys_per_step) - 1) != 0
            else:
                active = begin + i64(part) * target.warp_size + i64(j) < end
            if active:
                keys = [i64(warp.shfl(index, j + n)) for n in range(keys_per_step)]
                dots = streamed_dots(q, k, position, keys, height, keys_per_step, step)
                for n in [offset for offset in range(keys_per_step)]:
                    if lane == j + n:
                        saved = [dots[n * height + i] for i in range(height)]
        if own < end:
            if skip_empty == 0:
                live = visible_rows(
                    mask, mask_mod, keep, position, span, filters, i64(index), slot, height, side, interleaved
                )
            saved = modify_scores(scale, score_mod, bias, position, filters[1], saved, i64(index), live, height)
        else:
            saved = [f32(-math.inf) for _ in range(height)]
        high = [max(high[i], saved[i]) for i in range(height)]
        for shift in range(butterfly_steps(target.warp_size)):
            high = [max(x, warp.shfl_xor(x, 1 << shift)) for x in high]
    else:
        for j in range(target.warp_size):
            pos = begin + i64(part) * target.warp_size + i64(j)
            if pos < end:
                key, slot = mask.locate(first, pos)
                dots = streamed_dots(q, k, position, [key], height, 1, step)
                live = visible_rows(mask, mask_mod, keep, position, span, filters, key, slot, height, side, interleaved)
                scores = modify_scores(scale, score_mod, bias, position, filters[1], dots, key, live, height)
                if lane == j:
                    saved = scores
                    index = u32(key)
                high = [max(high[i], scores[i]) for i in range(height)]
    if skip_empty != 0:
        used = saved[0] != -math.inf
        for score in saved[1:]:
            used = used or score != -math.inf
        if not used:
            index = u32(0xFFFFFFFF)
    indices[tid] = index
    publish_rows(peaks, high, parts, height)
    for j in [n for n in range(parts)]:
        high = [max(high[i], peaks[i * parts + j]) for i in range(height)]
    prob = [math.exp(saved[i] - high[i]) for i in range(height)]
    stage_columns(weights, [prob[i] if saved[i] != -math.inf else f32(-1) for i in range(height)])
    publish_rows(masses, [warp.sum(p) for p in prob], parts, height)
    total = [pairwise_sum([masses[i * parts + j] for j in range(parts)], parts) for i in range(height)]
    if keys_per_step > 1:
        full = own < end
        for score in saved:
            full = full and score != -math.inf
        return total, block.all(full)
    return total, False


@kernel
def weight_values[F: fp](
    v: Tensor[F, L[4]],
    position: tuple[i64, i64, i64],
    shared: tuple[Vector[u32], Vector[f32]],
    length: i64,
    shape: tuple[int, int, int, int, int],
    weighted: list[f32],
    complete: bool,
    skip_empty: int = 0,
) -> list[f32]:
    """Only a fully visible tile can omit both the tail and masked-NaN guards."""
    b, head, offset = position
    indices, weights = shared
    parts, columns, panels, height, unroll = shape
    for base in range(0, parts * target.warp_size, unroll):
        for j in [n for n in range(unroll)]:
            col = indices[base + j]
            if skip_empty == 0 or col != u32(0xFFFFFFFF):
                probs = [weights[i * parts * target.warp_size + base + j] for i in range(height)]
                values = [
                    v[b, head, col, offset + d * panels * i64(block.num_threads())].to(f32)
                    if (d + 1 < columns or offset + d * panels * i64(block.num_threads()) < v.shape[3])
                    and (complete or i64(base + j) < length)
                    else f32(0)
                    for d in range(columns)
                ]
                weighted = [
                    math.where(
                        complete or probs[i // columns] != -1.0,
                        math.fma(probs[i // columns], values[i % columns], weighted[i]),
                        weighted[i],
                    )
                    for i in range(height * columns)
                ]
    return weighted


@kernel
def grouped_panels[F: fp, M: fp, O: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    filtered=False,
    biased=False,
    triangular=False,
    heads_per_kv: int = 1,
    parts: int = 8,
    columns: int = 1,
    panels: int = 1,
    step: int = 4,
    height: int = 2,
    side: int = 1,
    interleaved=False,
    unroll: int = 1,
    keys_per_step: int = 1,
    skip_empty: int = 0,
    cooperate=False,
    marks=0,
    observe=False,
) -> None:
    """Reuse keys and values across verified peers with a single score tile."""
    static_assert(height > 0 and height <= target.warp_size and side > 0, "invalid query group")
    static_assert(height % side == 0 or side % height == 0, "unaligned query group")
    static_assert(panels > 0 and columns > 0 and step > 0 and parts > 0, "invalid panel geometry")
    static_assert(unroll > 0 and target.warp_size % unroll == 0, "invalid value loop step")
    b, h = i64(block.index().z), i64(block.index().y)
    first = i64(block.index().x) * height
    head = h // heads_per_kv
    tid = block.thread_rank()
    begin, end, same = checked_span(mask, first, height, side, parts, cooperate)
    fits = block.all(end - begin <= parts * target.warp_size)
    if observe:
        mark_guard(marks, same and fits)
        if not (same and fits):
            mark_guard(marks, same, 1, 2)
            mark_guard(marks, fits, 1, 3)
    if same and fits:
        peaks = shared_array(f32, parts * height)
        masses = shared_array(f32, parts * height)
        weights = shared_array(f32, parts * target.warp_size * height)
        indices = shared_array(u32, parts * target.warp_size)
        totals, full = panel_scores(
            q,
            k,
            mask,
            scale,
            score_mod,
            mask_mod,
            keep,
            bias,
            (b, h, head, first),
            (begin, end),
            (peaks, masses, weights, indices),
            (filtered, biased, triangular),
            parts,
            height,
            step,
            side,
            interleaved,
            keys_per_step,
            skip_empty,
        )
        shape = (parts, columns, panels, height, unroll)
        if observe:
            mark_guard(marks, keys_per_step > 1 and full, 1, 1)
        for stripe in range(panels):
            offset = i64(stripe) * i64(block.num_threads()) + i64(tid)
            weighted = [f32(0) for _ in range(height * columns)]
            if keys_per_step > 1 and full:
                weighted = weight_values(
                    v,
                    (b, head, offset),
                    (indices, weights),
                    end - begin,
                    shape,
                    weighted,
                    True,
                )
            else:
                weighted = weight_values(
                    v,
                    (b, head, offset),
                    (indices, weights),
                    end - begin,
                    shape,
                    weighted,
                    False,
                    skip_empty,
                )
            for i, x in enumerate(weighted):
                d = offset + i % columns * panels * i64(block.num_threads())
                mass = totals[i // columns]
                if d < v.shape[3]:
                    out[b, h, first + i // columns, d] = x / (mass if mass > 0 else 1.0)
    else:
        for row in range(height):
            score_panels(
                q,
                k,
                v,
                mask,
                out,
                scale,
                score_mod,
                mask_mod,
                keep,
                bias,
                filtered,
                biased,
                triangular,
                heads_per_kv,
                parts,
                0,
                columns,
                1,
                False,
                panels,
                step,
                1,
                height,
                row,
                cooperate,
            )
            block.sync()
