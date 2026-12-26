"""Kernels of attention over the keys that a mask lists: one query a thread or a warp, with a running softmax."""

from ... import Kernel, Tensor, Vector, block, items, kernel, math, shared_array, static_assert, target, warp, zeros
from ...la.collectives import butterfly_steps, lane_sum, reduce_scatter_sum
from ...la.sparse import PackedRows
from ...la.sparse.rows import pop_lane, window_cursor
from ...lang.nv.words import feature_words
from ...lang.staging import stage_columns
from ...types import Integer, L, f32, fp, i64, u32, u64
from .constants import LOWEST
from .kernels import include
from .panel_merge import fold_vectors, stripe_weights
from .stream import AllKeys, allowed, preload_key, sample_key, stream_dot


@kernel
def unchanged(score: f32, b: i64, h: i64, i: i64, j: i64) -> f32:
    return score


@kernel
def visible(b: i64, h: i64, i: i64, j: i64) -> bool:
    return True


@kernel
def causal(b: i64, h: i64, i: i64, j: i64) -> bool:
    """Allow keys through the current query position."""
    return j <= i


@kernel
def online[F: fp, M: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    triangular: bool,
    width: int = 1,
) -> None:
    """One query per thread with the accumulator in registers."""
    for b, h, row in items(q.shape[0], q.shape[1], q.shape[2]):
        query = q[b, h, row, :].to(f32)
        high = LOWEST
        mass = f32(0.0)
        weighted = zeros(f32, width)
        for col, slot in mask.slots(row, u32(0), u32(1)):
            key = i64(col)
            score = f32(-math.inf)
            if allowed(mask, mask_mod, (b, h, row, key, slot), triangular):
                dot = (query * k[b, h, key, :].to(f32)).sum() * scale
                score = score_mod(dot, b, h, row, key)
            values = math.where(score != -math.inf, v[b, h, key, :].to(f32), 0.0)
            high, mass, weighted = include(high, mass, weighted, score, 1.0, values)
        out[b, h, row, :] = weighted / (mass if mass > 0.0 else 1.0)


@kernel
def lane_keys[F: fp, M: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    triangular=False,
    depth: int = 1,
    width: int = 1,
    parts: int = 1,
    height: int = 1,
    cooperate=False,
) -> None:
    """Distribute keys across lanes, carrying a short value vector per lane."""
    static_assert(parts > 0 and height > 0 and (parts == 1 or height == 1), "split keys or distribute rows")
    tid = block.thread_rank()
    lane = tid % target.warp_size
    b, h = i64(block.index().z), i64(block.index().y)
    row = i64(block.index().x) * height + i64(tid // (parts * target.warp_size))
    static_assert(depth > 0 and width > 0, "lane vectors require positive feature widths")
    query = [q[b, h, row, i].to(f32) for i in range(depth)]
    state = [f32(0) for _ in range(width)]
    high, mass = f32(LOWEST), f32(0)
    first = tid if parts > 1 else lane
    for col, slot in mask.warp_slots(row, first, u32(parts * target.warp_size), cooperate):
        key = i64(col)
        score = f32(-math.inf)
        if allowed(mask, mask_mod, (b, h, row, key, slot), triangular):
            dot = f32(0)
            for i, feature in enumerate(query):
                dot = math.fma(feature, k[b, h, key, i].to(f32), dot)
            score = score_mod(dot * scale, b, h, row, key)
        peak = max(high, score)
        prior, weight = math.exp(high - peak), math.exp(score - peak)
        high, mass = peak, mass * prior + weight
        state = [
            state[i] * prior + weight * math.where(score != -math.inf, v[b, h, key, i].to(f32), 0.0)
            for i in range(width)
        ]
    peak = high
    for step in range(butterfly_steps(target.warp_size)):
        peak = max(peak, warp.shfl_xor(peak, 1 << step))
    factor = math.exp(high - peak)
    total = lane_sum(mass * factor)
    value = reduce_scatter_sum([x * factor for x in state], width)
    if parts > 1:
        fold_vectors(out, (b, h, row), (peak, total), value, (parts, width))
    elif lane < width:
        out[b, h, row, lane] = value / (total if total > 0 else 1.0)


@kernel
def fold_warps[I: Integer](
    part: u32, lane: I, high: f32, mass: f32, weighted: list[f32], parts: int, columns: int
) -> tuple[f32, f32, list[f32]]:
    """Merge online softmax states in warp zero."""
    peaks = shared_array(f32, (parts + 3) // 4 * 4)
    masses = shared_array(f32, (parts + 3) // 4 * 4)
    states = shared_array(f32, columns * parts * target.warp_size)
    stage_columns(states, weighted)
    if lane == 0:
        peaks[part] = high
        masses[part] = mass
    block.sync()
    if part == 0:
        peak = high
        for other in range(1, parts):
            peak = max(peak, peaks[other])
        scale = math.exp(high - peak)
        high, mass = peak, mass * scale
        weighted = [weighted[i] * scale for i in range(columns)]
        for other in range(1, parts):
            scale = math.exp(peaks[other] - peak)
            mass += masses[other] * scale
            weighted = [
                weighted[i] + states[(i * parts + other) * target.warp_size + lane] * scale for i in range(columns)
            ]
    block.sync()
    return high, mass, weighted


@kernel
def fold_stripes[O: fp](
    out: Tensor[O, L[4]],
    position: tuple[i64, i64, i64, u32, u32],
    stats: tuple[f32, f32],
    weighted: list[f32],
    shape: tuple[int, int, int, int],
) -> None:
    """Each lane merges independent partials for its own output columns."""
    b, h, row, part, lane = position
    high, mass = stats
    groups, parts, columns, vector = shape
    stripe = target.warp_size // groups
    peaks = shared_array(f32, (parts + 3) // 4 * 4)
    masses = shared_array(f32, (parts + 3) // 4 * 4)
    states = shared_array(f32, columns * parts * stripe)
    stage_columns(states, weighted)
    if lane == 0:
        peaks[part] = high
        masses[part] = mass
    block.sync()
    scales, total = stripe_weights(peaks, masses, parts)
    for i in [n for n in range((columns + parts - 1) // parts)]:
        column = feature_column(lane, i * parts + part, stripe, vector)
        if column < out.shape[3]:
            value = f32(0)
            for j, scale in enumerate(scales):
                value = math.fma(states[((i * parts + part) * parts + j) * stripe + lane], scale, value)
            out[b, h, row, column] = value / total


@kernel
def feature_column[I: Integer, P: Integer](lane: I, position: P, stripe: int, vector: int) -> I:
    return (lane + position // vector * stripe) * vector + position % vector


@kernel
def key_tiles[F: fp, M: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]] | Vector[u64],
    v: Tensor[F, L[4]] | Vector[u64],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    triangular: bool,
    parts: int = 1,
    chunk: int = 4,
    depth: int = 1,
    columns: int = 1,
    height: int = 1,
    offset_row: i64 | int = 0,
    window: int = 0,
    groups: int = 1,
    vector: int = 1,
    compact: int = 0,
    cooperate=False,
) -> None:
    """A warp combines a register tile of scores before updating its running state."""
    static_assert(window == 0 or window == chunk * groups, "a key window must cover one update")
    static_assert(chunk > 0, "a key tile must be nonempty")
    b, h, row = i64(block.index().z), i64(block.index().y), i64(block.index().x) * height + offset_row
    stripe = target.warp_size // groups
    index = block.thread_rank() % stripe
    lane = i64(index) if compact != 0 else index
    part = u32(0) if parts == 1 and groups == 1 else block.thread_rank() // stripe
    static_assert(depth > 0 and columns > 0, "feature tiles must be nonempty")
    plane = u32(0)
    if vector == 4:
        plane = u32(b * q.shape[1] + h) * mask.columns
        query = [
            q[b, h, row, feature_column(lane, i, stripe, vector)].to(f32)
            if feature_column(lane, i, stripe, vector) < q.shape[3]
            else f32(0)
            for i in range(depth)
        ]
    else:
        query = [
            q[b, h, row, lane + i * stripe].to(f32) if i + 1 < depth or lane + i * stripe < q.shape[3] else f32(0)
            for i in range(depth)
        ]
    high, mass = f32(LOWEST), f32(0.0)
    weighted = [f32(0) for _ in range(columns)]
    begin, end = mask.warp_span(row, cooperate)
    packed_key, live, source = u32(0), u32(0), u32(0)
    static_assert(compact == 0 or window == 1, "ballot traversal needs one key per update")
    start = begin + i64(part // groups) * groups * chunk
    for offset in range(start, end, parts * (target.warp_size if compact != 0 else groups * chunk)):
        if window > 0 and (compact != 0 or source == 0):
            cursor = window_cursor(offset, warp.lane(), parts, window)
            packed_key = preload_key(mask, mask_mod, (b, h, row, cursor, end), triangular)
            live = u32(warp.ballot(packed_key != u32(0xFFFFFFFF)))
        if compact != 0 or window == 0 or (live >> source) & ((1 << window) - 1) != 0:
            for _ in range(math.popc(live) if compact != 0 else 1):
                if compact != 0:
                    source, live = pop_lane(live)
                tile = [
                    sample_key(
                        query,
                        depth,
                        k,
                        mask,
                        b,
                        h,
                        row,
                        lane,
                        offset + i64(part % groups) * chunk + j,
                        end,
                        scale,
                        score_mod,
                        mask_mod,
                        triangular,
                        window > 0,
                        packed_key,
                        source + (part % groups) * chunk + j,
                        groups,
                        vector,
                        plane,
                        q,
                    )
                    for j in range(chunk)
                ]
                peak = high
                for score, _key in tile:
                    peak = max(peak, score)
                prior = math.exp(high - peak)
                high, mass = peak, mass * prior
                weighted = [weighted[i] * prior for i in range(columns)]
                for score, key in tile:
                    weight = math.exp(score - peak)
                    mass += weight
                    if vector == 4:
                        values = feature_words(v, out, plane + u32(key), (lane, stripe, columns), score != -math.inf)
                    else:
                        values = [
                            v[b, h, key, lane + i * stripe].to(f32)
                            if (i + 1 < columns or lane + i * stripe < v.shape[3]) and score != -math.inf
                            else f32(0)
                            for i in range(columns)
                        ]
                    weighted = [math.fma(values[i], weight, weighted[i]) for i in range(columns)]
        if window > 0 and compact == 0:
            source = (source + window) % target.warp_size
    if parts > 1 or groups > 1 or window > 0:
        fold_stripes(out, (b, h, row, part, index), (high, mass), weighted, (groups, parts * groups, columns, vector))
    else:
        for i, value in enumerate(weighted):
            d = lane + i * stripe
            if d < v.shape[3]:
                out[b, h, row, d] = value / (mass if mass > 0.0 else 1.0)


@kernel
def fold_rows[O: fp](
    out: Tensor[O, L[4]],
    b: i64,
    h: i64,
    first: i64,
    peaks: list[f32],
    masses: list[f32],
    state: list[f32],
    parts: int,
    columns: int,
    height: int,
) -> None:
    """Publish all warp states once, then assign each row to one warp."""
    lane, part = block.thread_rank() % target.warp_size, block.thread_rank() // target.warp_size
    highs = shared_array(f32, parts * height)
    sums = shared_array(f32, parts * height)
    states = shared_array(f32, parts * height * columns * target.warp_size)
    stage_columns(states, state)
    static_assert(height <= target.warp_size, "each row needs a publishing lane")
    if lane < height:
        high, mass = peaks[0], masses[0]
        for i, peak in enumerate(peaks):
            high = peak if lane == i else high
            mass = masses[i] if lane == i else mass
        highs[lane * parts + part] = high
        sums[lane * parts + part] = mass
    block.sync()
    for row in range(part, u32(height), u32(parts)):
        base = row * parts
        high = highs[base]
        for j in range(1, parts):
            high = max(high, highs[base + j])
        mass = f32(0)
        result = [f32(0) for _ in range(columns)]
        for j in range(parts):
            factor = math.exp(highs[base + j] - high)
            mass += sums[base + j] * factor
            result = [
                result[d] + states[((row * columns + d) * parts + j) * target.warp_size + lane] * factor
                for d in range(columns)
            ]
        for i, x in enumerate(result):
            d = lane + i * target.warp_size
            if d < out.shape[3]:
                out[b, h, first + i64(row), d] = x / (mass if mass > 0 else 1.0)


@kernel
def parallel[F: fp, M: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    triangular=False,
    width: int = 1,
    parts: int = 1,
    preload=False,
) -> None:
    """Each warp visits disjoint slots. The first folds their online states in shared memory."""
    b, h, row = i64(block.index().z), i64(block.index().y), i64(block.index().x)
    static_assert(parts > 0, "a key partition needs at least one warp")
    lane, part = block.thread_rank() % target.warp_size, block.thread_rank() // target.warp_size
    query = q[b, h, row, lane].to(f32) if preload else f32(0.0)
    for start in range(0, width, target.warp_size):
        d = start + lane
        high = LOWEST
        mass = f32(0.0)
        weighted = f32(0.0)
        for col, slot in mask.slots(row, u32(part), u32(parts)):
            key = i64(col)
            if allowed(mask, mask_mod, (b, h, row, key, slot), triangular):
                dot = query * k[b, h, key, lane].to(f32) if preload else stream_dot(q, k, (b, h, row, key), lane)
                score = score_mod(lane_sum(dot) * scale, b, h, row, key)
                if score != -math.inf and d < width:
                    high, mass, weighted = include(high, mass, weighted, score, 1.0, v[b, h, key, d].to(f32))
        if parts > 1:
            high, mass, merged = fold_warps(part, lane, high, mass, [weighted], parts, 1)
            weighted = merged[0]
        if part == 0 and d < width:
            out[b, h, row, d] = weighted / (mass if mass > 0.0 else 1.0)
