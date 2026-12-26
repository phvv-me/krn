"""Online attention over a shared key pattern with per-head score and mask functions."""

from contextlib import nullcontext
from dataclasses import field, replace
from time import perf_counter_ns

from ... import (
    Blocks,
    Kernel,
    Tensor,
    Vector,
    block,
    items,
    kernel,
    math,
    shared_array,
    static_assert,
    target,
    tracing,
    warp,
    zeros,
)
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import node
from ...facts.targets import Apple
from ...la.collectives import butterfly_steps, lane_sum, reduce_scatter_sum
from ...la.sparse import Bsr, Coo, Csr, Ell, OrderedCoo, PackedRows
from ...la.sparse.rows import (
    checked_span,
    group_slot,
    longest_row,
    pop_lane,
    window_cursor,
)
from ...lang.guards import mark_guard
from ...lang.nv.words import feature_words
from ...lang.staging import stage_columns
from ...runtime.words import as_words, word_access
from ...structure import Constraint, Decision, structure
from ...types import Integer, L, bf16, f16, f32, fp, i64, u1, u32, u64
from ...types.numbers.floating import name_of
from .. import modifiers
from ..guards import guarded
from ..held import held, selected
from ..modifiers import Function, Modifier
from ..row_schedule import RowSchedule, RowWork, Split, partition_rows, shared_allocation, statistic_padding
from ..tiles import grid_limits
from .call import _output, attention
from .constants import LINE, LOWEST, MMA, WIDEST_ROW
from .grouped import grouped_panels
from .kernels import include
from .panel_merge import fold_vectors, stripe_weights
from .plan import PRICED
from .request import Request
from .sizes import Sizes
from .stream import AllKeys, adjust, allowed, preload_key, sample_key, score_panels, stream_dot
from .striped import Stripes, fastest_stripes, keeps_rules
from .stripes import listed_rows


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
def online[F: fp, M: fp, O: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    filtered: bool,
    biased: bool,
    triangular: bool,
    heads_per_kv: int = 1,
    width: int = 1,
) -> None:
    """One query per thread with the accumulator in registers."""
    for b, h, row in items(q.shape[0], q.shape[1], q.shape[2]):
        head = h // heads_per_kv
        query = q[b, h, row, :].to(f32)
        high = LOWEST
        mass = f32(0.0)
        weighted = zeros(f32, width)
        for col, slot in mask.slots(row, u32(0), u32(1)):
            key = i64(col)
            score = f32(-math.inf)
            if allowed(mask, keep, mask_mod, (b, h, row, key, slot), (filtered, triangular)):
                dot = (query * k[b, head, key, :].to(f32)).sum() * scale
                score = adjust(dot, bias, score_mod, b, h, row, key, biased)
            values = math.where(score != -math.inf, v[b, head, key, :].to(f32), 0.0)
            high, mass, weighted = include(high, mass, weighted, score, 1.0, values)
        out[b, h, row, :] = weighted / (mass if mass > 0.0 else 1.0)


@kernel
def lane_keys[F: fp, M: fp, O: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: AllKeys | PackedRows[M],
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
    head = h // heads_per_kv
    static_assert(depth > 0 and width > 0, "lane vectors require positive feature widths")
    query = [q[b, h, row, i].to(f32) for i in range(depth)]
    state = [f32(0) for _ in range(width)]
    high, mass = f32(LOWEST), f32(0)
    first = tid if parts > 1 else lane
    for col, slot in mask.warp_slots(row, first, u32(parts * target.warp_size), cooperate):
        key = i64(col)
        score = f32(-math.inf)
        if allowed(mask, keep, mask_mod, (b, h, row, key, slot), (filtered, triangular)):
            dot = f32(0)
            for i, feature in enumerate(query):
                dot = math.fma(feature, k[b, head, key, i].to(f32), dot)
            score = adjust(dot * scale, bias, score_mod, b, h, row, key, biased)
        peak = max(high, score)
        prior, weight = math.exp(high - peak), math.exp(score - peak)
        high, mass = peak, mass * prior + weight
        state = [
            state[i] * prior + weight * math.where(score != -math.inf, v[b, head, key, i].to(f32), 0.0)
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
def key_tiles[F: fp, M: fp, O: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]] | Vector[u64],
    v: Tensor[F, L[4]] | Vector[u64],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    filtered: bool,
    biased: bool,
    triangular: bool,
    heads_per_kv: int = 1,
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
    head = h // heads_per_kv
    stripe = target.warp_size // groups
    index = block.thread_rank() % stripe
    lane = i64(index) if compact != 0 else index
    part = u32(0) if parts == 1 and groups == 1 else block.thread_rank() // stripe
    static_assert(depth > 0 and columns > 0, "feature tiles must be nonempty")
    plane = u32(0)
    if vector == 4:
        plane = u32(b * (q.shape[1] // heads_per_kv) + head) * mask.columns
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
            packed_key = preload_key(mask, keep, mask_mod, (b, h, row, cursor, end), (filtered, triangular))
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
                        head,
                        row,
                        lane,
                        offset + i64(part % groups) * chunk + j,
                        end,
                        scale,
                        score_mod,
                        mask_mod,
                        keep,
                        bias,
                        filtered,
                        biased,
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
                            v[b, head, key, lane + i * stripe].to(f32)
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
def group_logit[M: fp, B: fp](
    query: list[f32],
    keys: list[f32],
    mask: PackedRows[M],
    b: i64,
    h: i64,
    row: i64,
    key: i64,
    slot: i64,
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    filtered: bool,
    biased: bool,
    triangular: bool,
) -> f32:
    """Apply the row's support and modifiers after the warp dot product."""
    partial = f32(0)
    for i, x in enumerate(query):
        partial = math.fma(x, keys[i], partial)
    dot = lane_sum(partial)
    score = f32(-math.inf)
    if allowed(mask, keep, mask_mod, (b, h, row, key, slot), (filtered, triangular)):
        score = adjust(dot * scale, bias, score_mod, b, h, row, key, biased)
    return score


@kernel
def row_group[F: fp, M: fp, O: fp, B: fp](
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
    parts: int = 4,
    depth: int = 4,
    columns: int = 4,
    height: int = 2,
    side: int = 2,
    interleaved=False,
    marks=0,
    observe=False,
) -> None:
    """Share a key and value across adjacent queries with matching column indices."""
    static_assert(height > 0 and side > 0 and (side % height == 0 or height % side == 0), "unaligned query group")
    static_assert(depth > 0 and columns > 0 and parts > 0, "empty query tile")
    b, h, first = i64(block.index().z), i64(block.index().y), i64(block.index().x) * height
    lane, part = block.thread_rank() % target.warp_size, block.thread_rank() // target.warp_size
    begin, end, shared = checked_span(mask, first, height, side, parts)
    if observe:
        mark_guard(marks, shared)
    if not shared:
        for i in range(height):
            key_tiles(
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
                4,
                depth,
                columns,
                height,
                i,
            )
            block.sync()
    else:
        head = h // heads_per_kv
        query = [
            q[b, h, first + i // depth, lane + i % depth * target.warp_size].to(f32)
            if i % depth + 1 < depth or lane + i % depth * target.warp_size < q.shape[3]
            else f32(0)
            for i in range(height * depth)
        ]
        peaks = [f32(LOWEST) for _ in range(height)]
        masses = [f32(0) for _ in range(height)]
        state = [f32(0) for _ in range(height * columns)]
        for pos in range(begin + i64(part), end, parts):
            key, slot = mask.locate(first, pos)
            keys = [
                k[b, head, key, lane + d * target.warp_size].to(f32)
                if d + 1 < depth or lane + d * target.warp_size < k.shape[3]
                else f32(0)
                for d in range(depth)
            ]
            values = [
                v[b, head, key, lane + d * target.warp_size].to(f32)
                if d + 1 < columns or lane + d * target.warp_size < v.shape[3]
                else f32(0)
                for d in range(columns)
            ]
            scores = [
                group_logit(
                    query[i * depth : (i + 1) * depth],
                    keys,
                    mask,
                    b,
                    h,
                    first + i,
                    key,
                    group_slot(slot, i, end - begin, side, interleaved),
                    scale,
                    score_mod,
                    mask_mod,
                    keep,
                    bias,
                    filtered,
                    biased,
                    triangular,
                )
                for i in range(height)
            ]
            high = [max(peaks[i], scores[i]) for i in range(height)]
            prior = [math.exp(peaks[i] - high[i]) for i in range(height)]
            weights = [math.exp(scores[i] - high[i]) for i in range(height)]
            peaks = high
            masses = [math.fma(masses[i], prior[i], weights[i]) for i in range(height)]
            state = [
                math.fma(
                    weights[i // columns],
                    math.where(scores[i // columns] != -math.inf, values[i % columns], 0.0),
                    state[i] * prior[i // columns],
                )
                for i in range(height * columns)
            ]
        fold_rows(out, b, h, first, peaks, masses, state, parts, columns, height)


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
def parallel[F: fp, M: fp, O: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    update: Kernel[..., tuple[f32, f32, f32]],
    filtered=False,
    biased=False,
    triangular=False,
    heads_per_kv: int = 1,
    width: int = 1,
    parts: int = 1,
    preload=False,
) -> None:
    """Each warp visits disjoint slots. The first folds their online states in shared memory."""
    b, h, row = i64(block.index().z), i64(block.index().y), i64(block.index().x)
    static_assert(parts > 0, "a key partition needs at least one warp")
    head = h // heads_per_kv
    lane, part = block.thread_rank() % target.warp_size, block.thread_rank() // target.warp_size
    query = q[b, h, row, lane].to(f32) if preload else f32(0.0)
    for start in range(0, width, target.warp_size):
        d = start + lane
        high = LOWEST
        mass = f32(0.0)
        weighted = f32(0.0)
        for col, slot in mask.slots(row, u32(part), u32(parts)):
            key = i64(col)
            if allowed(mask, keep, mask_mod, (b, h, row, key, slot), (filtered, triangular)):
                if preload:
                    dot = query * k[b, head, key, lane].to(f32)
                else:
                    dot = stream_dot(q, k, (b, h, row, head, key), lane)
                score = adjust(lane_sum(dot) * scale, bias, score_mod, b, h, row, key, biased)
                if score != -math.inf and d < width:
                    high, mass, weighted = update(high, mass, weighted, score, 1.0, v[b, head, key, d].to(f32))
        if parts > 1:
            high, mass, merged = fold_warps(part, lane, high, mass, [weighted], parts, 1)
            weighted = merged[0]
        if part == 0 and d < width:
            out[b, h, row, d] = weighted / (mass if mass > 0.0 else 1.0)


def flex_attention[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: PackedRows | Coo | None = None,
    score_mod: Function[S] | None = None,
    mask_mod: Function[M] | None = None,
    lanes: int | None = None,
    key_tile: int | None = None,
) -> Tensor:
    """Online attention over packed or implicit keys. Modifiers receive batch, head, query and key indices."""
    if score_mod is not None:
        score_mod = modifiers.bind(score_mod)
    if mask_mod is not None:
        mask_mod = modifiers.bind(mask_mod)
    return dispatch(q, k, v, mask, score_mod, mask_mod, lanes, key_tile=key_tile)


def standard(q: Tensor, k: Tensor, v: Tensor, triangular: bool, out: Tensor | None = None) -> Tensor:
    given = {} if out is None else {"out": out}
    if tracing.active():
        start = perf_counter_ns()
        support = "causal" if triangular else "full"
        decision = Decision(
            operands=tuple(structure(x) for x in (q, k, v)),
            target=q.device.target.arch,
            mode="auto",
            operation="attention",
            algorithm="standard",
            output_dtype=name_of(q.dtype),
            order=("attention", parallel.name, online.name),
            refused=(),
            policy="standard implicit support with unmodified scores",
            implementation="attention",
            bodies=(unchanged.name, causal.name if triangular else visible.name),
            parameters=(("support", support),),
        )
        with tracing.scheduled(decision):
            tracing.finish(start, "selection", "attention", decision.target, "attention", decision=decision)
            return attention(q, k, v, causal=triangular, **given)
    return attention(q, k, v, causal=triangular, **given)


def dispatch[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: PackedRows | Coo | None,
    score_mod: Modifier[S] | None,
    mask_mod: Modifier[M] | None,
    lanes: int | None,
    *,
    key_tile: int | None = None,
    keep: Tensor | None = None,
    bias: Tensor | None = None,
    scale: float | None = None,
    triangular: bool = False,
    grouped: bool = False,
    out: Tensor | None = None,
    way: Stripes | None = None,
) -> Tensor:
    if triangular and mask_mod is None:
        return dispatch(
            q,
            k,
            v,
            mask,
            score_mod,
            causal,
            lanes,
            key_tile=key_tile,
            keep=keep,
            bias=bias,
            scale=scale,
            grouped=grouped,
            out=out,
            way=way,
        )
    if (
        mask is None
        and lanes is None
        and key_tile is None
        and way is None
        and score_mod is None
        and (mask_mod is None or mask_mod is causal)
        and keep is None
        and bias is None
        and scale is None
        and not grouped
    ):
        return standard(q, k, v, mask_mod is causal, out)
    run = _packed if isinstance(mask, PackedRows) else _modified
    call = q, k, v, mask, score_mod, mask_mod, lanes, keep, bias, scale, triangular, grouped, key_tile
    if out is None and way is None:
        return run(*call)
    return run(*call, out, way)


type _Choice = tuple[_RowTile | None, tuple[Constraint, ...]]


def _are_met(checks: tuple[Constraint, ...]) -> bool:
    return all(check.passed for check in checks)


_APPLE_SPLIT = 4
"""How many times fewer slots split a row's tiles on Apple, whose cores keep more SIMD-groups busy (2026-12-23)."""
_LANE_VALUES = "value_columns_per_lane"
_PAIRED_STRIPES = 32
_QUAD_STRIPES = 4


def _tile_refusal(ask: Request) -> str:
    """Why a warp cannot score several keys at once, empty where it can."""
    most = _PAIRED_STRIPES if ask.key_tile in (None, 2) else _QUAD_STRIPES
    if not ask.cooperative or ask.lanes == 1 or ceildiv(ask.widest, ask.warp) > most:
        return "needs a cooperative warp and feature widths within the register budget"
    return ask.refusal if ask.rows is not None else ""


def _tile_keys(ask: Request) -> tuple[int, str]:
    """Keys a warp scores at once: four of up to four features a lane, else two."""
    if ask.key_tile == 1:
        return 1, "explicit streaming update"
    if refusal := _tile_refusal(ask):
        if ask.key_tile:
            raise ValueError(f"key_tile={ask.key_tile} {refusal}")
        return 1, refusal
    if ask.key_tile:
        return ask.key_tile, "explicit keys per warp update"
    if ceildiv(ask.widest, ask.warp) > _QUAD_STRIPES:
        return 2, "two keys limit register use across wide feature stripes"
    return 4, "share each score across feature stripes"


def _tile(ask: Request) -> _RowTile:
    """Score several keys an update where the keys of a row can be read in any order, else stream them."""
    if ask.key_tile is not None and (type(ask.key_tile) is not int or ask.key_tile not in (1, 2, 4, 8, 16)):
        raise ValueError("key_tile must be 1, 2, 4, 8 or 16")
    keys, policy = _tile_keys(ask)
    merged = 4 * (ask.warp * ceildiv(ask.values, ask.warp) + 2)
    early = _APPLE_SPLIT if keys > 1 and isinstance(ask.target, Apple) else 1
    split = Split(keys, early * ask.room, ask.target.shared_bytes // merged)
    threshold = ask.shortest if ask.widest <= ask.lane_features and ask.key_tile in (None, 1) else 0
    schedule = partition_rows(ask.target, ask.work, ask.lanes, split, threshold=threshold)
    if schedule.lanes == 1:
        return _RowTile(online, schedule, 1, policy if keys == 1 else "one thread per short row", include.name)
    if keys > 1:
        return _RowTile(key_tiles, schedule, keys, policy, "tile_peak")
    return _RowTile(parallel, schedule, 1, policy, include.name)


def _vector_tile(ask: Request) -> _Choice:
    """One key a lane, of up to 24 features or 32 on Apple. Without a spare warp a block takes four whole rows."""
    if not ask.cooperative:
        return None, ()
    checks = (
        Constraint("vector_features", ask.widest, maximum=ask.lane_features),
        Constraint("row_work", ask.work.extent, minimum=ask.shortest),
    )
    schedule = partition_rows(ask.target, ask.work, None, Split(ask.warp, ask.room))
    full = schedule.parts == 1 and 0 < ask.room <= 1 and ask.work.rows % 4 == 0
    tile = _VectorTile(lane_keys, schedule, 1, "one key per lane", "lane_peak", 4 if full else 1)
    return (tile if _are_met(checks) else None), checks


@node
class _RowTile:
    """One launch choice shared by execution and reflection."""

    body: Kernel[..., None]
    schedule: RowSchedule
    chunk: int
    policy: str
    update: str
    height: int = 1
    skip_empty: bool = False
    groups: int = 1
    kv_access: str = ""
    compact: bool = False
    panels: int = 1
    retained: int = 0
    vote_bytes: int = 0
    query_step: int = 0
    unroll: int = 4
    dot_keys: int = 1
    peer_filter: bool = False
    preload: bool = False

    @property
    def threads(self) -> int:
        return self.schedule.lanes

    @property
    def window(self) -> int:
        """Slots covered by a single vote check."""
        return self.chunk * self.groups if self.skip_empty else 0

    @property
    def words(self) -> bool:
        return self.kv_access == "aligned"

    def after(self, checks: tuple[Constraint, ...]) -> _RowTile:
        """This tile, reflecting first the limits that led to it."""
        return replace(self, schedule=replace(self.schedule, checks=(*checks, *self.schedule.checks)))

    def features(self, width: int, lanes: int) -> int:
        """Number of features per lane, including the padded final word."""
        unit = 4 if self.words else 1
        return (width + lanes * unit - 1) // (lanes * unit) * unit

    def grid(self, rows: int, heads: int, batches: int) -> Blocks:
        return Blocks(rows // self.height * (1 if self.retained else self.panels), heads, batches, threads=self.threads)

    def loads(self, scalar_bytes: int) -> tuple[tuple[str, str | int], ...]:
        if not self.kv_access:
            return ()
        return (
            ("kv_load_bytes", 8 if self.words else scalar_bytes),
            ("kv_access", self.kv_access),
            ("kv_tail", "guard final word stripe" if self.words else "guard scalar loads"),
            *((("kv_offset_bits", 32),) if self.words else ()),
        )

    def parameters(
        self,
        widths: tuple[int, int],
        layout: tuple[int, int],
        features: tuple[int, int],
        *,
        scalar_bytes: int,
    ) -> tuple[tuple[str, int | str], ...]:
        (width, values), (side, common), (depth, columns) = widths, layout, features
        schedule, height, chunk = self.schedule, self.height, self.chunk
        chosen, parts, group = schedule.lanes, schedule.parts * self.groups, schedule.warp // self.groups
        peers = self.body is grouped_panels
        key_filter = "preload" if self.preload or self.window else "per score"
        if self.compact:
            key_filter = "live ballot"
        elif self.peer_filter:
            key_filter = "peer ballot"
        panels = peers or self.body is score_panels
        stride = chosen if panels else group
        unroll = self.unroll if panels else 0
        merge = "shared_peak" if parts > 1 else "none"
        if self.groups > 1 or self.window or (self.body is key_tiles and parts > 1):
            merge = "parallel_columns"
        elif panels:
            merge = "block_peak"
        elif height > 1:
            merge = "parallel_rows"
        tiled = self.body is key_tiles or chunk > 1 or height > 1
        merge_columns = 0 if panels else columns if tiled else 1
        guarded = height > 1 and height > side
        shared = 4 * (height + int(guarded)) * parts * (group * merge_columns + 2) if parts > 1 else 0
        padding = statistic_padding(parts) if height == 1 or guarded else 0
        if panels:
            padding += 8
            shared = 8 * (chosen * max(1, self.retained) + parts + 1)
            if peers:
                shared += 4 * ((height + 1) * chosen + 2 * height * parts) + self.vote_bytes
            if self.retained > 1:
                shared += 4 * self.retained
                padding += 4 * (-self.retained % 4)
        return (
            *schedule.parameters(),
            *self.loads(scalar_bytes),
            *shared_allocation(shared, padding or None),
            ("value_unroll", unroll),
            ("key_index_preload", int(self.preload or self.skip_empty or self.dot_keys > 1)),
            *(
                (
                    ("dot_keys", self.dot_keys),
                    ("peer_filter", int(self.peer_filter)),
                    ("dot_guard", "warp ballot over visible peers" if self.peer_filter else "row length"),
                    ("value_skip", "all peer scores excluded" if self.peer_filter else "none"),
                    ("score_reduction", "warp.sum"),
                    ("mass_reduction", "warp.sum + adjacent pairs"),
                    ("mass_levels", (parts - 1).bit_length()),
                    ("value_reduction", "sequential fma"),
                    ("score_owner", "key lane" if self.dot_keys > 1 else "warp"),
                    ("key_exchange", "warp.shfl" if self.dot_keys > 1 else "direct"),
                    ("value_guard", "block.all over final scores and tail" if self.dot_keys > 1 else "per score"),
                )
                if peers
                else ()
            ),
            ("groups_per_warp", self.groups),
            ("score_lanes", group if chosen > 1 else 1),
            ("skip_empty_keys", self.dot_keys if self.peer_filter else self.window),
            ("key_filter", key_filter),
            *((("ballot_slots", schedule.warp), ("ballot_order", "lowest live lane first")) if self.compact else ()),
            (_LANE_VALUES, columns if tiled else 0),
            ("rows_per_block", height if chosen > 1 else 0),
            ("block_side", side),
            ("common_rows", common),
            (
                "key_check",
                "block.all over lengths and ordered columns"
                if guarded
                else "shared block indices"
                if peers
                else "none",
            ),
            ("fallback", "score_panels" if peers else "key_tiles" if guarded else "none"),
            ("fallback_key_tile", chosen if peers else 4 if guarded else 0),
            *((("vote_bytes", self.vote_bytes),) if self.vote_bytes else ()),
            ("kv_reuse", "query_rows" if height > 1 else "none"),
            ("merge", merge),
            ("key_tile", chunk),
            ("key_tile_policy", self.policy),
            ("update", self.update),
            ("value_width", values),
            ("query_width", width),
            ("query_preload", int(not self.query_step and (tiled or (chosen > 1 and width == group)))),
            *(
                (
                    ("value_panels", self.panels),
                    ("score_cache_slots", self.retained * chosen),
                    ("score_cache_check", "live row length" if self.retained else "none"),
                    ("overflow_score_passes", self.panels),
                    ("query_stream", int(self.query_step > 0)),
                    ("query_unroll", self.query_step),
                )
                if panels
                else ()
            ),
            ("accumulator", "f32"),
            ("score_passes", 1 if self.retained else self.panels if tiled or chosen == 1 else columns),
            ("merge_columns", merge_columns if parts > 1 else 0),
            ("query_pad_lanes", depth * group - width if tiled and not self.query_step else 0),
            ("value_pad_lanes", columns * stride * self.panels - values if tiled else 0),
        )


@node
class _VectorTile(_RowTile):
    """One independent vector per lane, reduced over the keys of its row."""

    @property
    def threads(self) -> int:
        return self.height * self.schedule.lanes

    def parameters(
        self,
        widths: tuple[int, int],
        layout: tuple[int, int],
        features: tuple[int, int],
        *,
        scalar_bytes: int,
    ) -> tuple[tuple[str, int | str], ...]:
        width, values = widths
        parts = self.schedule.parts
        payload = 4 * parts * (values + 2) if parts > 1 else 0
        shared = (payload + 15) // 16 * 16
        return (
            *self.schedule.parameters(),
            ("rows_per_block", self.height),
            ("warps_per_block", self.height * parts),
            ("block_side", layout[0]),
            ("common_rows", layout[1]),
            *shared_allocation(payload, shared - payload),
            ("merge", "shared_vectors" if parts > 1 else "warp_peak"),
            ("merge_columns", values if parts > 1 else 0),
            ("reduction", "reduce_scatter_sum"),
            ("result_lanes", values),
            ("score_lanes", 1),
            ("groups_per_warp", 1),
            (_LANE_VALUES, values),
            ("query_width", width),
            ("value_width", values),
            ("query_preload", 1),
            ("key_tile", self.chunk),
            ("key_tile_policy", self.policy),
            ("update", self.update),
            ("accumulator", "f32"),
            ("score_passes", 1),
            ("kv_reuse", "none"),
            ("fallback", "none"),
        )


@node
class _ListTile(_RowTile):
    """A block a row, whose groups of lanes take its keys in turn as `way` says."""

    way: Stripes = field(kw_only=True)

    @property
    def threads(self) -> int:
        return self.way.groups * self.way.lanes

    def grid(self, rows: int, heads: int, batches: int) -> Blocks:
        return self.way.grid(rows * heads * batches)

    def parameters(
        self,
        widths: tuple[int, int],
        layout: tuple[int, int],
        features: tuple[int, int],
        *,
        scalar_bytes: int,
    ) -> tuple[tuple[str, int | str], ...]:
        (width, values), (side, common), way = widths, layout, self.way
        each = ceildiv(values, way.lanes)
        return (
            *self.schedule.parameters(),
            ("rows_per_block", 1),
            ("groups", way.groups),
            ("group_lanes", way.lanes),
            ("step_keys", way.depth),
            ("block_side", side),
            ("common_rows", common),
            ("kv_load_bytes", 8 if way.words else scalar_bytes),
            ("skip_empty_keys", way.depth * self.schedule.warp // way.lanes),
            ("key_filter", "preload"),
            ("query_width", width),
            ("value_width", values),
            (_LANE_VALUES, each),
            ("merge", "columns a thread" if way.groups > 1 else "none"),
            *shared_allocation(4 * way.groups * (way.lanes * each + 2) if way.groups > 1 else 0),
            ("accumulator", "f32"),
            ("score_passes", 1),
            ("fallback", "none"),
        )


@node
class _ScatterTile(_RowTile):
    """Keep a warp's scores in registers until the value reduction."""

    def parameters(
        self,
        widths: tuple[int, int],
        layout: tuple[int, int],
        features: tuple[int, int],
        *,
        scalar_bytes: int,
    ) -> tuple[tuple[str, int | str], ...]:
        (width, values), (side, common), (depth, columns) = widths, layout, features
        height, parts = self.height, self.schedule.parts
        return (
            *self.schedule.parameters(),
            *self.loads(scalar_bytes),
            ("rows_per_block", height),
            ("block_side", side),
            ("common_rows", common),
            ("key_check", "ordered columns" if side < height else "shared block indices"),
            ("key_tile", self.chunk),
            ("key_tile_policy", self.policy),
            ("key_index_preload", 1),
            ("kv_reuse", "query_rows"),
            ("score_reduction", "reduce_scatter_sum"),
            ("score_owner", "lane % rows_per_block"),
            ("dot_keys", 32 // height),
            ("mass_reduction", "striped_sum"),
            ("value_unroll", 32),
            ("score_lanes", 32),
            ("score_passes", 1),
            ("query_width", width),
            ("query_preload", 1),
            ("query_pad_lanes", depth * 32 - width),
            ("value_width", values),
            (_LANE_VALUES, columns),
            ("value_pad_lanes", columns * 32 - values),
            ("accumulator", "f32"),
            ("update", self.update),
            ("merge", "parallel_rows"),
            *shared_allocation(4 * (height + 1) * parts * (32 * columns + 2), statistic_padding(parts) or None),
            ("fallback", "key_tiles"),
            ("fallback_key_tile", 4),
            ("variable_span", 0),
            ("span_alignment", parts * 32),
            ("span_capacity", parts * 32),
            ("fallback_when", "different columns, a span of another length, or zero stored value"),
        )


def _scatter_limits(ask: Request, height: int) -> tuple[Constraint, ...]:
    """The launch hint selects a candidate. Each block verifies its actual span before sharing."""
    side, work = ask.side or 1, ask.work
    return (
        Constraint("scatter_query", ask.width, 65, 128),
        Constraint("scatter_values", ask.values, 65, 128),
        Constraint("scatter_slots", work.extent, 256, 256),
        Constraint("scatter_remainder", work.extent % 32, maximum=0),
        Constraint("scatter_tail", work.rows % height, maximum=0),
        Constraint("scatter_alignment", max(side, height) % min(side, height), maximum=0),
        Constraint("scatter_peers", max(ask.common, side), minimum=height),
        Constraint("scatter_uneven", int(work.uneven), maximum=0),
        Constraint("scatter_padding", ask.padding, maximum=0),
        Constraint("scatter_modified", int(ask.modified), maximum=0),
    )


def _scatter_tile(ask: Request) -> _Choice:
    """A block of queries with the same keys reads each key once and holds a warp's scores in registers."""
    if ask.refusal or ask.half or ask.arch not in ("sm_86", "sm_120a"):
        return None, ()
    height = 8
    checks = _scatter_limits(ask, height)
    if not _are_met(checks):
        return None, checks
    from .scatter import scatter_rows

    schedule = RowSchedule(ask.work.extent, 32, "reduce score tiles across queries sharing a warp of keys")
    return _ScatterTile(scatter_rows, schedule, 32, "one key per lane across all queries", "warp_peak", height), checks


@node
class _MatrixTile(_RowTile):
    """Eight queries share a transposed 16-key register product."""

    guard_reason: str = ""
    masked: bool = False

    def guard(self) -> str:
        if self.masked:
            return "warp vote on visible keys"
        return "warp vote on packed values" if self.skip_empty else "none"

    def features(self, width: int, lanes: int) -> int:
        return (width + 15) // 16

    def parameters(
        self,
        widths: tuple[int, int],
        layout: tuple[int, int],
        features: tuple[int, int],
        *,
        scalar_bytes: int,
    ) -> tuple[tuple[str, int | str], ...]:
        (width, values), (side, common), (depth, columns) = widths, layout, features
        return (
            *self.schedule.parameters(),
            ("matrix", "mma.sync.m16n8k16"),
            ("weight_terms", 2),
            ("query_panels", depth),
            ("value_panels", columns),
            ("query_pad_lanes", depth * 16 - width),
            ("value_pad_lanes", columns * 16 - values),
            ("rows_per_block", self.height),
            ("block_side", side),
            ("common_rows", common),
            ("kv_reuse", "query_rows"),
            ("key_check", "block.all over lengths and ordered columns" if side < 8 else "block structure"),
            ("key_tile", self.chunk),
            ("key_tile_policy", self.policy),
            ("update", self.update),
            ("value_width", values),
            ("query_width", width),
            ("accumulator", "f32"),
            ("score_passes", 1),
            ("merge", "parallel_panels"),
            ("panel_guard", self.guard()),
            ("panel_guard_reason", self.guard_reason),
            ("shared_bytes", 4 * self.schedule.parts * (16 + columns * 128)),
            ("fallback", "key_tiles"),
            ("fallback_key_tile", 1),
            ("fallback_when", "different row support or nonfinite partial output"),
        )

    def product(self, q: Tensor) -> Kernel[..., tuple[f32, f32, f32, f32]]:
        if q.dtype not in MMA:
            raise TypeError("matrix attention requires FP16 or BF16")
        return MMA[q.dtype]


def _matrix_limit(ask: Request) -> str:
    """Why eight rows cannot share one product of the matrix unit, empty where they can."""
    if ask.arch not in ("sm_86", "sm_120a"):
        return "no measured eight-row matrix schedule on this target"
    minimum = 64 if ask.arch == "sm_120a" else 66
    if not ask.half or not ask.spans(minimum, 128) or ask.width % 2 or ask.values % 2:
        return f"requires complete half pairs at feature widths {minimum} to 128"
    if ask.work.rows % 8 or ask.common < 8 or ask.refusal:
        return "requires groups of eight rows with matching columns"
    if ask.side not in (0, 2, 4, 8, 16):
        return "unsupported block side"
    if not ask.work.reaches(256):
        return "short key partitions"
    return "prefer key windows from 50% empty strips" if ask.padding >= 50 else ""


def _panel_guard(ask: Request) -> tuple[bool, str]:
    if ask.masked:
        return True, "filter before the matrix product"
    if ask.padding < 33:
        return False, "fewer than 33% empty strips"
    panels = ceildiv(ask.width, 16), ceildiv(ask.values, 16)
    if isinstance(ask.rows, Ell) and ask.arch == "sm_86" and ask.q.dtype is f16 and panels == (7, 7):
        return False, "avoid local memory for seven FP16 ELL panels on SM86"
    return True, "at least 33% empty strips"


def _matrix_tile(ask: Request) -> _MatrixTile:
    from .panels import shared_panels

    skip, reason = _panel_guard(ask)
    return _MatrixTile(
        shared_panels,
        RowSchedule(256, 32, "eight warps divide the keys of eight queries"),
        16,
        "reuse K and V across eight rows",
        "panel_peak",
        8,
        skip_empty=skip,
        guard_reason=reason,
        masked=ask.masked,
    )


def _window_tile(
    ask: Request, groups: int, chunk: int, policy: str, warps: int = 2, *, compact: bool = False
) -> _RowTile:
    return _RowTile(
        key_tiles,
        RowSchedule(warps * ask.warp, ask.warp, policy),
        chunk,
        "vote on upcoming slots before loading keys and values",
        "tile_peak",
        skip_empty=True,
        groups=groups,
        compact=compact,
    )


def _group_warps(arch: str, height: int) -> int:
    if arch == "sm_86" and height == 4:
        return 2
    if arch == "sm_120a" and height == 8:
        return 8
    return 4


def _reuse_tile(ask: Request) -> _Choice:
    """Queries of one block read each key and value once, where the blocks still fill the device."""
    side, work, blackwell = ask.side, ask.work, ask.arch == "sm_120a"
    local = side == 2 and work.uneven and blackwell
    reuse = ask.common == 8 and side in (0, 2, 4) and work.rows % 8 == 0 and not local
    if not (reuse or (side in (2, 4, 8, 16) and work.rows % side == 0)):
        return None, ()
    height = 8 if reuse else min(side, 8)
    if reuse and blackwell and isinstance(ask.rows, Csr | OrderedCoo):
        height = 4
    checks = (
        Constraint("reuse_slots", work.extent, minimum=16),
        Constraint("group_blocks", ask.launched // height, minimum=ask.units),
    )
    schedule = RowSchedule(
        _group_warps(ask.arch, height) * ask.warp,
        ask.warp,
        "verify shared columns before reusing K/V" if reuse else "reuse K/V across queries in a stored block",
    )
    policy = "stay within two-row blocks for uneven lengths" if local else "one key per warp shared across rows"
    tile = _RowTile(row_group, schedule, 1, policy, "row_peak", height)
    return (tile if _are_met(checks) else None), checks


def _window_policy(ask: Request) -> str:
    if ask.padding >= 33:
        return "empty strips in packed rows"
    if ask.work.uneven:
        return "uneven row lengths"
    if isinstance(ask.rows, Csr | OrderedCoo | Ell) and ask.common != 8:
        return "independent rows"
    if ask.arch == "sm_86" or (ask.arch == "sm_120a" and not isinstance(ask.rows, Ell)):
        return "split long uniform rows across lane groups"
    return ""


def _kv_access(ask: Request) -> str:
    """Explain why a window can read aligned words or needs scalar features."""
    if ask.arch not in ("sm_86", "sm_120a"):
        return "scalar target policy"
    if ask.widest < 96 and isinstance(ask.rows, Csr if ask.arch == "sm_120a" else Ell):
        return "narrow feature rows"
    return _aligned_features(ask.k, ask.v)


def _aligned_features(k: Tensor, v: Tensor) -> str:
    for name, operand in (("K", k), ("V", v)):
        reason = word_access(operand)
        if reason != "aligned":
            return f"{name}: {reason}"
        if operand.view.span_bytes // 8 > 0xFFFFFFFF:
            return f"{name}: word offset exceeds u32"
    return "aligned"


def _window_loads(ask: Request, tile: _RowTile) -> _RowTile:
    if not tile.skip_empty:
        return tile
    if tile.compact:
        if not ask.half or ask.arch != "sm_120a" or not isinstance(ask.rows, OrderedCoo):
            return replace(tile, kv_access="scalar features from live ballot lanes")
        access = _aligned_features(ask.k, ask.v)
        if access == "aligned":
            return replace(tile, kv_access=access)
        schedule = replace(
            tile.schedule,
            lanes=8 * tile.schedule.warp,
            policy="eight warps split scalar ordered COO ballot traversal",
        )
        return replace(tile, schedule=schedule, kv_access=access)
    if not ask.half:
        return tile
    if tile.groups == 1:
        access = "scalar wide rows on SM86" if ask.arch == "sm_86" else _aligned_features(ask.k, ask.v)
        return replace(tile, kv_access=access)
    access = _kv_access(ask)
    if access == "aligned" and tile.groups == 2:
        checks = tile.schedule.checks
        parts, chunk = (4, 4) if isinstance(ask.rows, Ell) else (2, 4)
        if isinstance(ask.rows, Csr):
            independent = (
                Constraint("csr_common_rows", int(ask.rows.common_rows), 1, 1),
                Constraint("csr_uneven", int(ask.work.uneven), maximum=0),
                Constraint("csr_modified", int(ask.modified), maximum=0),
            )
            checks += independent
            parts, chunk = (4, 4) if _are_met(independent) else (2, 8)
        schedule = replace(tile.schedule, lanes=parts * tile.schedule.warp, checks=checks)
        return replace(tile, schedule=schedule, chunk=chunk, kv_access=access)
    return replace(tile, kv_access=access)


def _half_tile(ask: Request) -> _Choice:
    """Skip empty strips, split independent rows or reuse common keys of 65 to 128 half features."""
    if ask.refusal or not ask.half or not ask.spans(65, 128):
        return None, ()
    if ask.arch not in ("sm_86", "sm_120a"):
        return None, ()
    if ask.work.reaches(256) and (policy := _window_policy(ask)):
        pairs = ask.arch == "sm_120a" and isinstance(ask.rows, Csr | Ell)
        return _window_tile(ask, 2 if pairs else 4, 2, policy), ()
    return _reuse_tile(ask)


def _shared_tile(ask: Request) -> _Choice:
    """One score tile for adjacent queries of 769 to 1,024 features with the same keys."""
    policy = ask.target.measured("attention", _QUERY_GROUPS)
    if ask.refusal or ask.masked or not policy or not ask.spans(769, 1024):
        return None, ()
    if not (config := policy.panel):
        return None, (Constraint("panel_queries", 1, minimum=2),) if policy.wide else ()
    if not ask.half and ask.work.extent > config.warps * ask.warp:
        config = _LONG_PANEL
    checks = (
        Constraint("panel_slots", ask.work.extent, minimum=128 if ask.half else 64),
        Constraint("group_blocks", ask.launched // config.height, minimum=ask.units),
        *config.limits(ask),
    )
    return (config.tile(ask) if _are_met(checks) else None), checks


def _wide_tile(ask: Request) -> _Choice:
    """A schedule for one query of 769 to 1,024 features over at least 128 keys."""
    policy = ask.target.measured("attention", _QUERY_GROUPS)
    if ask.refusal or not policy or not (policy.panel or policy.wide):
        return None, ()
    if not ask.spans(769, 1024) or not ask.work.reaches(128):
        return None, ()
    if ask.half:
        checks = (Constraint("window_slots", ask.work.extent, minimum=256),)
        tile = _window_tile(ask, 1, 2, "one full warp per wide feature stripe", 4)
        return (tile if _are_met(checks) else None), checks
    return _wide_panel(ask, blocks=policy.panel is not None)


def _wide_panel(ask: Request, *, blocks: bool) -> _Choice:
    """Two warps share the FP32 weights of a wide row, where the device has no more of them to give.

    blocks: whether rows of stored blocks do too."""
    if ask.masked:
        policy = "skip filtered key pairs before wide FP32 dot products"
        return _window_tile(ask, 1, 2, policy, 2 if ask.arch == "sm_86" else 4), ()
    checks: tuple[Constraint, ...] = (Constraint("idle_warps", int(ask.room), maximum=4),)
    if stored := isinstance(ask.rows, Bsr):
        blackwell = ask.arch == "sm_120a"
        padding = Constraint("empty_strips", ask.padding, minimum=33 if blackwell else 40)
        if padding.passed:
            warps, keys = (8, 1) if blackwell else (2, 2)
            return _window_tile(ask, 1, keys, "skip empty strips before wide FP32 dot products", warps), (padding,)
        checks = (padding, *checks)
    if not checks[-1].passed or (stored and not blocks):
        return None, checks
    schedule = RowSchedule(2 * ask.warp, ask.warp, "two warps share weights across wide FP32 value rows")
    policy = "one key per lane in shared memory"
    return _RowTile(score_panels, schedule, schedule.lanes, policy, "shared_weights", preload=not stored), checks


@node
class _Filter:
    """Bounds and warp partition for a packed key window."""

    minimum: int
    maximum: int
    warps: int
    groups: int
    keys: int
    compact: bool = False

    def limits(self, ask: Request) -> tuple[Constraint, ...]:
        return (
            Constraint("filter_query", ask.width, self.minimum, self.maximum),
            Constraint("filter_values", ask.values, self.minimum, self.maximum),
            Constraint("filter_slots", ask.work.extent, 256),
        )

    def tile(self, ask: Request) -> _RowTile:
        if self.compact:
            reason = "iterate live ballot lanes before wide dot products"
        elif ask.masked:
            reason = "skip masked FP32 windows before dot products"
        else:
            reason = "split feature stripes across independent FP32 accumulators"
        return _window_tile(ask, self.groups, self.keys, reason, self.warps, compact=self.compact)


_UNFILTERED: dict[tuple[str, type], _Filter] = {
    ("sm_86", f32): _Filter(65, 128, 2, 4, 2),
    ("sm_120a", f32): _Filter(65, 128, 2, 2, 2),
}
_FILTERED: dict[tuple[str, type], _Filter] = {
    ("sm_86", f32): _Filter(65, 128, 2, 4, 4),
    ("sm_120a", f32): _Filter(65, 128, 4, 1, 4),
    **{(arch, dtype): _Filter(769, 1024, 4, 1, 1, compact=True) for arch in ("sm_86", "sm_120a") for dtype in MMA},
}


@node
class _ResidentPanel:
    """Switch above threshold features per lane when one key tile covers the row."""

    threshold: int
    columns: int
    keys: int
    step: int


_RESIDENT_PANELS: dict[tuple[str, type], _ResidentPanel] = {
    **{("gfx1201", dtype): _ResidentPanel(10, 10, 2, 8) for dtype in (f16, bf16)},
    **{("sm_86", dtype): _ResidentPanel(20, 20, 1, 4) for dtype in (f16, bf16)},
    **{("sm_120a", dtype): _ResidentPanel(40, 20, 2, 8) for dtype in (f16, bf16)},
    ("sm_120a", f32): _ResidentPanel(40, 20, 2, 16),
}


@node
class _QueryGroup:
    """Live accumulator budget when queries share a streamed key."""

    height: int
    columns: int
    step: int
    unroll: int = 1
    dot_keys: int = 1
    warps: int = 8
    peer_filter: bool = False

    def limits(self, ask: Request) -> tuple[Constraint, ...]:
        height, side = self.height, ask.side or 1
        return (
            Constraint("shared_keys", ask.work.extent, maximum=self.warps * ask.warp),
            Constraint("query_group", max(side, ask.common), minimum=height),
            Constraint("group_tail", ask.work.rows % height, maximum=0),
            Constraint("group_alignment", max(side, height) % min(side, height), maximum=0),
        )

    def tile(self, ask: Request) -> _RowTile:
        threads = self.warps * ask.warp
        capacity = threads * self.columns
        single = Constraint("single_panel", ask.values, maximum=capacity)
        plan = RowSchedule(threads, ask.warp, "share streamed K/V across adjacent queries", (single,))
        return _RowTile(
            grouped_panels,
            plan,
            threads,
            "one tile per group with independent fallback",
            "shared_weights",
            height=self.height,
            panels=ceildiv(ask.values, capacity),
            retained=1,
            query_step=self.step,
            unroll=self.unroll,
            dot_keys=self.dot_keys,
            peer_filter=self.peer_filter or (ask.masked and self.dot_keys > 1),
            vote_bytes=4 * plan.parts if ask.arch == "apple_m4" else 0,
        )


@node
class _QueryPolicy:
    """Bound peer reuse for a single panel and for longer feature streams."""

    base: _QueryGroup
    stream: _QueryGroup
    panel: _QueryGroup | None = None
    stream_limit: int = 0
    wide: bool = False


_NV_PANEL = _QueryGroup(8, 4, 4, 2)
_LONG_PANEL = _QueryGroup(8, 2, 4, dot_keys=4, warps=16, peer_filter=True)
_BLACKWELL = _QueryPolicy(_QueryGroup(2, 20, 4), _QueryGroup(8, 8, 4, dot_keys=4), _NV_PANEL)
_AMPERE = _QueryPolicy(_QueryGroup(4, 10, 4), _QueryGroup(4, 8, 4, dot_keys=4), _NV_PANEL, stream_limit=40)
_QUERY_GROUPS = {
    "sm_86": _AMPERE,
    "sm_90a": replace(_AMPERE, panel=None, wide=True),
    "sm_110a": _BLACKWELL,
    "sm_120a": _BLACKWELL,
    "gfx1201": _QueryPolicy(_QueryGroup(4, 10, 4), _QueryGroup(8, 8, 4, dot_keys=8)),
    "apple_m4": _QueryPolicy(_QueryGroup(2, 20, 4), _QueryGroup(8, 8, 4, dot_keys=8)),
}


def _score_tile(ask: Request) -> _Choice:
    """Share the scores of a row past 1,024 features across bounded panels of its values."""
    threads = 8 * ask.warp
    if ask.refusal or ask.warp != 32 or ask.widest <= _PAIRED_STRIPES * ask.warp or ask.values <= 2 * ask.warp:
        return None, ()
    if not (policy := ask.target.measured("attention", _QUERY_GROUPS)):
        return _independent_tile(ask)
    peers = max(ask.side, ask.common)
    checks = (Constraint("multi_key_peers", peers, minimum=policy.stream.height),)
    if policy.stream_limit:
        checks += (Constraint("multi_key_width", ask.widest, maximum=policy.stream_limit * threads),)
    config = policy.stream if _are_met(checks) else policy.base
    if peers < config.height:
        config = replace(config, height=2)
    sharing = (Constraint("shared_features", ask.narrowest, minimum=4 * threads + 1), *config.limits(ask))
    if not _are_met(sharing):
        tile, limits = _independent_tile(ask)
        return tile, (*checks, *sharing, *limits)
    config, limits = _long_group(ask, config)
    return config.tile(ask), (*checks, *sharing, *limits)


def _long_group(ask: Request, config: _QueryGroup) -> tuple[_QueryGroup, tuple[Constraint, ...]]:
    """More columns or features a step where one streamed key serves more than 10,240 features."""
    if config.dot_keys > 1:
        return config, ()
    minimum = 40 * 8 * ask.warp + 1
    if ask.arch == "gfx1201" and not ask.half:
        wide = Constraint("wide_group", ask.narrowest, minimum=minimum)
        return (replace(config, columns=20) if wide.passed else config), (wide,)
    if ask.arch == "sm_120a":
        deep = Constraint("long_query", ask.width, minimum=minimum)
        return (replace(config, step=16) if deep.passed else config), (deep,)
    return config, ()


def _independent_tile(ask: Request) -> tuple[_RowTile, tuple[Constraint, ...]]:
    """Plan the score cache and value panels for one query."""
    arch, rows, extent = ask.arch, ask.rows, ask.work.extent
    threads = 8 * ask.warp
    preload = Constraint("query_registers", ask.width, maximum=4 * ask.warp)
    short = Constraint("value_unroll", ask.values, maximum=threads * 8)
    cache = Constraint("score_cache", extent, maximum=4 * threads)
    checks = (preload, short, cache)
    step = 8
    if arch == "sm_86":
        step = 1 if isinstance(rows, Ell) else 4
    columns, unroll = 40, 4 if short.passed else 1
    if panel := _RESIDENT_PANELS.get((arch, ask.q.dtype)):
        wide = Constraint("wide_values", ask.values, minimum=threads * panel.threshold + 1)
        tiles = ceildiv(extent, threads) if wide.passed else 0
        fit = Constraint("paired_value_tiles" if panel.keys == 2 else "resident_tiles", tiles, 1, 1)
        checks = (*checks, wide, fit)
        if fit.passed:
            columns, unroll, step = panel.columns, panel.keys, panel.step
            if arch == "sm_120a" and isinstance(rows, (Csr, OrderedCoo)):
                step = 16
    capacity = threads * columns
    single = Constraint("single_panel", ask.values, maximum=capacity)
    tile = _RowTile(
        score_panels,
        RowSchedule(threads, ask.warp, "share scores across bounded value panels"),
        threads,
        f"one score per lane, up to {columns} value columns per thread",
        "shared_weights",
        panels=ceildiv(ask.values, capacity),
        retained=ceildiv(extent, threads) if not single.passed and cache.passed else 0,
        query_step=0 if preload.passed else step,
        unroll=unroll,
        preload=(arch == "sm_86" and isinstance(rows, Ell)) or (arch == "apple_m4" and not preload.passed),
    )
    return tile, (*checks, single)


def _band_tile(ask: Request) -> _Choice:
    """The key window measured for this feature width."""
    config = (_FILTERED if ask.masked else _UNFILTERED).get((ask.arch, ask.q.dtype))
    if ask.refusal or ask.warp != 32 or config is None:
        return None, ()
    checks = config.limits(ask)
    return (config.tile(ask) if _are_met(checks) else None), checks


_SPECIAL = (_scatter_tile, _vector_tile, _band_tile, _shared_tile, _wide_tile, _half_tile, _score_tile)


def _list_tile(ask: Request, way: Stripes) -> _ListTile:
    """The row kernel cut as `way` says."""
    return _ListTile(
        listed_rows,
        RowSchedule(way.groups * way.lanes, ask.warp, PRICED),
        way.depth,
        "keys of a group of lanes a step",
        "step_peak",
        way=way,
    )


def _priced_tile(ask: Request) -> _ListTile | None:
    """The cheapest cut of the row kernel, None for too many rows, too wide ones or a device with rules."""
    lines = grid_limits(ask.q.device.adapter.limits.max_grid)[1]
    if keeps_rules(ask.target) or ask.widest > WIDEST_ROW or ask.launched > LINE * lines:
        return None
    sizes = Sizes.of(ask.q, ask.k, ask.v, work=ask.work if ask.rows is not None else None)
    return _list_tile(ask, fastest_stripes(sizes, ask.target, ask.units or 1)[1])


def _ruled_tile(ask: Request) -> _RowTile:
    """The first special case that holds, else a register tile."""
    checks: tuple[Constraint, ...] = ()
    for special in _SPECIAL:
        tile, limits = special(ask)
        checks = (*checks, *limits)
        if tile:
            return _window_loads(ask, tile.after(checks))
    return _tile(ask).after(checks)


def _select(ask: Request) -> tuple[_RowTile, str]:
    """The tile of a call, and why eight rows share no matrix product."""
    if ask.way is not None:
        return _list_tile(ask, ask.way), "pinned way"
    if ask.pinned:
        return _tile(ask), "pinned row schedule"
    if priced := _priced_tile(ask):
        return priced, "the row kernel is priced here"
    limit = _matrix_limit(ask)
    return _ruled_tile(ask) if limit else _matrix_tile(ask), limit


def _modified[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: PackedRows | Coo | None,
    score_mod: Modifier[S] | None,
    mask_mod: Modifier[M] | None,
    lanes: int | None,
    keep: Tensor | None,
    bias: Tensor | None,
    scale: float | None,
    triangular: bool,
    grouped: bool,
    key_tile: int | None,
    out: Tensor | None = None,
    way: Stripes | None = None,
) -> Tensor:
    """Choose a row schedule. Raw coordinates require validation on every call."""
    start = perf_counter_ns() if tracing.active() or isinstance(mask, PackedRows) else None
    out = _output(q, k, v, grouped=grouped, out=out)
    b, h, count, width = q.shape
    keys = k.shape[2]
    factor = width**-0.5 if scale is None else scale
    if mask is not None and (int(mask.rows), int(mask.columns)) != (count, keys):
        raise ValueError(f"attention mask must have shape {(count, keys)}")
    score = unchanged if score_mod is None else score_mod
    predicate = visible if mask_mod is None else mask_mod
    device = out.device
    slots = mask.values.shape[0] if mask is not None else count * keys
    work = RowWork(count, slots, longest_row(mask) if mask is not None else keys)
    rows = mask.by_row() if isinstance(mask, Coo) else mask
    masked = triangular or keep is not None or mask_mod is not None
    ask = Request(
        q,
        k,
        v,
        rows,
        work,
        masked=masked,
        modified=masked or bias is not None or score is not unchanged,
        lanes=lanes,
        key_tile=key_tile,
        way=way,
    )
    tile, limit = _select(ask)
    side = ask.side
    fn, schedule, height = tile.body, tile.schedule, tile.height
    parts, group = schedule.parts, schedule.warp // tile.groups
    cooperate = (
        isinstance(rows, OrderedCoo)
        and work.uneven
        and schedule.warp == 32
        and (
            fn is lane_keys
            or fn is listed_rows
            or (ask.arch == "apple_m4" and (fn is key_tiles or fn is grouped_panels))
        )
    )
    stride = tile.threads if fn is score_panels or fn is grouped_panels else group
    depth = 0 if tile.query_step else tile.features(width, group)
    columns = tile.features(v.shape[3], stride * tile.panels)
    if start is not None:
        operands = tuple(structure(x) for x in (q, k, v))
        if mask is not None:
            operands += (structure(mask),)
        operands += tuple(structure(x) for x in (keep, bias) if x is not None)
        decision = Decision(
            operands=operands,
            target=device.target.arch,
            mode="pinned" if ask.pinned else "auto",
            operation="attention",
            algorithm="online",
            output_dtype=name_of(q.dtype),
            order=(fn.name,)
            if ask.pinned or group == 1
            else tuple(
                dict.fromkeys(
                    (
                        fn.name,
                        *((score_panels.name,) if fn is grouped_panels else ()),
                        *((key_tiles.name,) if isinstance(tile, _ScatterTile) else ()),
                        parallel.name,
                        online.name,
                    )
                )
            ),
            refused=(
                *(((parallel.name, "target has no cooperative warp route"),) if group == 1 else ()),
                *((("shared_panels", limit),) if limit else ()),
            ),
            policy=schedule.policy,
            implementation=fn.name,
            bodies=(modifiers.name(score), modifiers.name(predicate)),
            parameters=(
                *device.target.adoption("attention"),
                *work.parameters(),
                *(() if fn is online else tile.grid(count, h, b).parameters()),
                *tile.parameters(
                    (width, v.shape[3]),
                    (side, ask.common),
                    (depth, columns),
                    scalar_bytes=k.view.itemsize,
                ),
                ("empty_strips_percent", ask.padding),
                ("keys", keys),
                ("query_heads", h),
                ("kv_heads", k.shape[1]),
                ("heads_per_kv", h // k.shape[1] if k.shape[1] else 0),
                ("scale", repr(factor)),
                ("causal", int(triangular or predicate is causal)),
                ("mask_tensor", int(keep is not None)),
                ("bias", int(bias is not None)),
                ("support", type(mask).__name__ if mask is not None else "implicit"),
                ("traversal", type(rows).__name__ if rows is not None else "AllKeys"),
                *(work.search_parameters(cooperate) if isinstance(rows, OrderedCoo) else ()),
                ("validation", "order and bounds" if isinstance(mask, Coo) else "none"),
                ("score_mod", modifiers.name(score)),
                *modifiers.bindings("score_mod", score),
                ("mask_mod", modifiers.name(predicate)),
                *modifiers.bindings("mask_mod", predicate),
            ),
        )
        scope = selected(start, decision)
    else:
        scope = nullcontext()
    with scope:
        if not b * h * count:
            return out
        args = (
            q,
            as_words(k) if tile.words else k,
            as_words(v) if tile.words else v,
            rows if rows is not None else AllKeys(columns=u32(keys)),
            out,
            factor,
            score,
            predicate,
            keep if keep is not None else 0,
            bias if bias is not None else 0,
        )
        flags = (keep is not None, bias is not None, triangular, h // k.shape[1])
        if fn is online:
            fn(*args, *flags, v.shape[3])
        else:
            launch = tile.grid(count, h, b)
            if isinstance(tile, _ListTile):
                cut = tile.way
                fn(
                    q,
                    k,
                    v,
                    *((as_words(k), as_words(v)) if cut.words else (None, None)),
                    *args[3:],
                    width,
                    v.shape[3],
                    cut.groups,
                    cut.lanes,
                    cut.depth,
                    cut.unit,
                    cut.window(work.extent, ask.warp),
                    filtered=keep is not None,
                    biased=bias is not None,
                    triangular=triangular,
                    cooperate=cooperate,
                    launch=launch,
                )
            elif isinstance(tile, _ScatterTile):
                assert rows is not None
                guarded(
                    fn,
                    q,
                    k,
                    v,
                    rows,
                    out,
                    factor,
                    h // k.shape[1],
                    parts,
                    depth,
                    columns,
                    height,
                    side or 1,
                    isinstance(rows, Ell),
                    launch=launch,
                    out=out,
                    fallback="key_tiles",
                    on_fallback=("shared_columns", "full_first_span"),
                )
            elif isinstance(tile, _MatrixTile):
                guarded(
                    fn,
                    *args,
                    *flags,
                    parts,
                    depth,
                    columns,
                    side or 1,
                    tile.product(q),
                    height,
                    isinstance(rows, Ell),
                    tile.skip_empty,
                    launch=launch,
                    out=out,
                    fallback="key_tiles",
                    on_fallback=("shared_columns",),
                )
            elif fn is row_group:
                guarded(
                    fn,
                    *args,
                    *flags,
                    parts,
                    depth,
                    columns,
                    height,
                    side or 1,
                    isinstance(rows, Ell),
                    launch=launch,
                    out=out,
                    fallback="key_tiles",
                )
            elif fn is grouped_panels:
                guarded(
                    fn,
                    *args,
                    *flags,
                    parts,
                    columns,
                    tile.panels,
                    tile.query_step,
                    height,
                    side or 1,
                    isinstance(rows, Ell),
                    tile.unroll,
                    tile.dot_keys,
                    int(tile.peer_filter),
                    cooperate,
                    launch=launch,
                    out=out,
                    fallback="score_panels",
                    on_pass=("unguarded_values",),
                    on_fallback=("shared_columns", "span_fits"),
                )
            elif fn is score_panels:
                fn(
                    *args,
                    *flags,
                    parts,
                    depth,
                    columns,
                    tile.unroll,
                    tile.preload,
                    tile.panels,
                    tile.query_step or 1,
                    tile.retained,
                    launch=launch,
                )
            elif isinstance(tile, _VectorTile):
                fn(*args, *flags, width, v.shape[3], parts, height, cooperate, launch=launch)
            elif fn is key_tiles:
                fn(
                    *args,
                    *flags,
                    parts,
                    tile.chunk,
                    depth,
                    columns,
                    1,
                    0,
                    tile.window,
                    tile.groups,
                    4 if tile.words else 1,
                    int(tile.compact),
                    cooperate,
                    launch=launch,
                )
            else:
                fn(*args, include, *flags, v.shape[3], parts, width == group, launch=launch)
    return out


_packed = held(_modified)
