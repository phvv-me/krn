"""Attention of a query row a block: a group of lanes takes some of its keys a step, and a lane some features of each.

A lane sends every read of a step before it waits for the first, and the scores, the weights and the sums never leave
the registers. The groups of a block meet once, at the end of the row.
"""

from ... import Kernel, Tensor, Vector, block, kernel, math, shared_array, target, warp
from ...la.collectives import lane_sum
from ...la.sparse import PackedRows
from ...lang.nv.words import feature_words
from ...lang.staging import stage_columns
from ...types import L, i64, u1, u64
from ...types.numbers.floating import f32, fp
from ...types.numbers.integer import u32
from .constants import LINE, LN2, LOG2_E, LOWEST, MISSING
from .row_merge import store_result
from .stream import AllKeys, adjust, preload_key


@kernel
def lane_columns(width: int, lanes: int, unit: int) -> list[u32]:
    """The columns of a row that a lane holds in a group of `lanes`, to which they are dealt out `unit` at a time.

    Neighbors then read side by side, and a load of the group takes whole cache lines."""
    each = (width + unit * lanes - 1) // (unit * lanes) * unit
    lane = warp.lane() % u32(lanes)
    return [(lane + u32(i // unit * lanes)) * u32(unit) + u32(i % unit) for i in range(each)]


@kernel
def lane_values[E: fp](
    x: Tensor[E, L[4]],
    words: Vector[u64] | None,
    batch: u32,
    head: u32,
    row: u32,
    columns: list[u32],
    width: int,
    lanes: int,
) -> list[f32]:
    """The values of a row at a lane's columns, with 0 past the row's end. `words` are the same values by 8 bytes."""
    if words is not None:
        place = (batch * u32(x.shape[1]) + head) * u32(x.shape[2]) + row
        return feature_words(words, x, place, (warp.lane() % u32(lanes), lanes, len(columns)), active=True)
    return [
        x[batch, head, row, column].to(f32)
        if len(columns) * lanes == width
        else math.where(column < width, x[batch, head, row, min(column, width - 1)].to(f32), f32(0))
        for column in columns
    ]


@kernel
def include_keys(
    high: f32, mass: f32, state: list[f32], scores: list[f32], shares: list[f32], values: list[list[f32]]
) -> tuple[f32, f32, list[f32]]:
    """Add some keys to a softmax held in base 2 at its largest score.

    A share is the mass a key stands for, 0 for one past the end."""
    top = high
    for score, share in zip(scores, shares, strict=False):
        top = max(top, math.where(share != 0.0, score, f32(LOWEST)))
    if top > high:
        prior = math.exp2(high - top)
        mass *= prior
        state = [x * prior for x in state]
    for score, share, row in zip(scores, shares, values, strict=False):
        if share != 0.0:
            weight = math.exp2(score - top)
            mass = math.fma(share, weight, mass)
            state = [math.fma(weight, x, y) for x, y in zip(row, state, strict=False)]
    return top, mass, state


@kernel
def join_column(table: Vector[f32], shares: list[f32], column: u32, values: int, lanes: int, unit: int) -> f32:
    """The sum that the groups of a block hold of a column, 0 past the row's end."""
    total = f32(0)
    if column < u32(values):
        turn = column // u32(unit)
        owner, place = turn % u32(lanes), turn // u32(lanes) * u32(unit) + column % u32(unit)
        for group, share in enumerate(shares):
            total = math.fma(table[place * block.num_threads() + u32(group * lanes) + owner], share, total)
    return total


@kernel
def join_groups(
    high: f32, mass: f32, state: list[f32], values: int, groups: int, lanes: int, unit: int
) -> tuple[f32, f32, list[u32], list[f32]]:
    """The softmax of a whole block, and the columns of it that a thread holds."""
    if groups == 1:
        return high, mass, lane_columns(values, lanes, unit), state
    peaks = shared_array(f32, (groups + 3) // 4 * 4)
    masses = shared_array(f32, (groups + 3) // 4 * 4)
    table = shared_array(f32, len(state) * groups * lanes)
    stage_columns(table, state)
    if warp.lane() % u32(lanes) == 0:
        peaks[block.thread_rank() // u32(lanes)] = high
        masses[block.thread_rank() // u32(lanes)] = mass
    block.sync()
    top = max([peaks[other] for other in range(groups)])
    shares = [math.exp2(peaks[other] - top) for other in range(groups)]
    total = f32(0)
    for other, share in enumerate(shares):
        total = math.fma(masses[other], share, total)
    each = (values + groups * lanes - 1) // (groups * lanes)
    columns = [block.thread_rank() + u32(i * groups * lanes) for i in range(each)]
    return top, total, columns, [join_column(table, shares, at, values, lanes, unit) for at in columns]


@kernel
def score_keys[F: fp](
    query: list[f32],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    k_words: Vector[u64] | None,
    v_words: Vector[u64] | None,
    batch: u32,
    head: u32,
    places: list[u32],
    features: int,
    values: int,
    lanes: int,
    unit: int,
) -> tuple[list[f32], list[list[f32]]]:
    """The product of the query with each key at `places`, and what a lane holds of their values."""
    keys, columns = lane_columns(features, lanes, unit), lane_columns(values, lanes, unit)
    read = [lane_values(k, k_words, batch, head, place, keys, features, lanes) for place in places]
    held = [lane_values(v, v_words, batch, head, place, columns, values, lanes) for place in places]
    dots = [f32(0) for _ in places]
    for i, feature in enumerate(query):
        dots = [math.fma(feature, key[i], dot) for key, dot in zip(read, dots, strict=False)]
    if lanes == target.warp_size:
        return [warp.sum(dot) for dot in dots], held
    return [lane_sum(dot, target.warp_size // lanes) for dot in dots], held


@kernel
def stripe_rows[F: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    k_words: Vector[u64] | None,
    v_words: Vector[u64] | None,
    out: Tensor[O, L[4]],
    stats: Tensor[f32, L[5]] | None,
    scale: f32,
    parts: u32,
    chunk: u32,
    features: int,
    values: int,
    groups: int,
    lanes: int,
    depth: int,
    unit: int,
    *,
    causal=False,
) -> None:
    """Attend a query row a block over its keys, or over one of its `parts` ranges of `chunk` keys.

    Blocks lie in lines of LINE. With `stats` a range leaves its sums for `join_ranges`."""
    rows, heads, ranges = max(u32(q.shape[2]), 1), max(u32(q.shape[1]), 1), max(parts, 1)
    index = block.index().x + block.index().y * LINE
    part, place = index % ranges, index // ranges
    row, stack = place % rows, place // rows
    head, batch = stack % heads, stack // heads
    exists = batch < u32(q.shape[0])
    batch = min(batch, max(u32(q.shape[0]), 1) - 1)
    source = head * u32(k.shape[1]) // heads
    keys = min(u32(k.shape[2]), row + 1) if causal else u32(k.shape[2])
    begin = part * chunk
    end = min(begin + chunk, keys) if exists else u32(0)
    slope = scale * f32(LOG2_E)
    query = lane_values(q, None, batch, head, row, lane_columns(features, lanes, unit), features, lanes)
    high, mass = f32(LOWEST), f32(0)
    state = [f32(0) for _ in lane_columns(values, lanes, unit)]
    own, turn = warp.lane() // u32(lanes) * u32(depth), u32(target.warp_size // lanes * depth)
    for first in range(begin + warp.index() * turn, end, u32(groups * depth)):
        places = [min(first + own + j, end - 1) for j in range(depth)]
        shares = [math.where(first + own + j < end, f32(1), f32(0)) for j in range(depth)]
        dots, held = score_keys(query, k, v, k_words, v_words, batch, source, places, features, values, lanes, unit)
        high, mass, state = include_keys(high, mass, state, [dot * slope for dot in dots], shares, held)
    high, mass, columns, sums = join_groups(high, mass, state, values, groups, lanes, unit)
    if exists:
        if stats is not None and block.thread_rank() == 0:
            stats[batch, head, row, part, 0] = high * f32(LN2)
            stats[batch, head, row, part, 1] = mass
        for column, x in zip(columns, sums, strict=False):
            if column < u32(values):
                out[batch, head, row * ranges + part, column] = x if stats is not None else x / mass


@kernel
def listed_rows[F: fp, M: fp, O: fp, B: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    k_words: Vector[u64] | None,
    v_words: Vector[u64] | None,
    mask: AllKeys | PackedRows[M],
    out: Tensor[O, L[4]],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    features: int,
    values: int,
    groups: int,
    lanes: int,
    depth: int,
    unit: int,
    window: int,
    *,
    filtered=False,
    biased=False,
    triangular=False,
    cooperate=False,
) -> None:
    """Attend a query row a block over the keys that a mask lists for it and that the filters admit.

    Each lane of a warp looks up one of the next `window` slots, from which its groups then take their keys, so a
    filter runs once a key. A row without keys gives 0."""
    rows, heads = max(u32(q.shape[2]), 1), max(u32(q.shape[1]), 1)
    index = block.index().x + block.index().y * LINE
    row, stack = index % rows, index // rows
    head, batch = stack % heads, stack // heads
    exists = batch < u32(q.shape[0])
    batch = min(batch, max(u32(q.shape[0]), 1) - 1)
    source = head * u32(k.shape[1]) // heads
    begin, stop = mask.warp_span(i64(row), cooperate)
    end = stop if exists else begin
    query = lane_values(q, None, batch, head, row, lane_columns(features, lanes, unit), features, lanes)
    high, mass = f32(LOWEST), f32(0)
    state = [f32(0) for _ in lane_columns(values, lanes, unit)]
    own, step = warp.lane() // u32(lanes) * u32(depth), target.warp_size // lanes * depth
    ahead = i64(warp.lane() % u32(window))
    for first in range(begin + i64(warp.index()) * window, end, groups * lanes // target.warp_size * window):
        place = i64(batch), i64(head), i64(row), first + ahead, end
        packed = preload_key(mask, keep, mask_mod, place, (filtered, triangular))
        live = warp.ballot(packed != u32(MISSING))
        for turn in range(0, window, step):
            if (live >> turn) & ((1 << step) - 1) != 0:
                found = [warp.shfl(packed, u32(turn) + own + u32(j)) for j in range(depth)]
                places = [math.where(key != u32(MISSING), key, u32(0)) for key in found]
                dots, held = score_keys(
                    query, k, v, k_words, v_words, batch, source, places, features, values, lanes, unit
                )
                scores = [
                    adjust(dot * scale, bias, score_mod, i64(batch), i64(head), i64(row), i64(key), biased)
                    for dot, key in zip(dots, places, strict=False)
                ]
                kept = [key != u32(MISSING) and x != -math.inf for key, x in zip(found, scores, strict=False)]
                shares = [math.where(each, f32(1), f32(0)) for each in kept]
                high, mass, state = include_keys(high, mass, state, [x * f32(LOG2_E) for x in scores], shares, held)
    high, mass, columns, sums = join_groups(high, mass, state, values, groups, lanes, unit)
    if exists:
        for column, x in zip(columns, sums, strict=False):
            if column < u32(values):
                out[batch, head, row, column] = x / (mass if mass > 0.0 else f32(1))


@kernel
def join_ranges[F: fp, O: fp](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    states: Tensor[f32, L[4]],
    stats: Tensor[f32, L[5]],
    out: Tensor[O, L[4]],
    scale: f32,
    values: int,
    groups: int,
    depth: int,
    *,
    causal=False,
) -> None:
    """Fold the key ranges of an output row a block, as `stripe_rows` folds keys.

    `stats` holds the largest score and the mass of each range. `causal` repairs a value that a later key made NaN."""
    rows, heads = max(u32(out.shape[2]), 1), max(u32(out.shape[1]), 1)
    parts = max(u32(stats.shape[3]), 1)
    index = block.index().x + block.index().y * LINE
    row, stack = index % rows, index // rows
    head, batch = stack % heads, stack // heads
    exists = batch < u32(out.shape[0])
    batch = min(batch, max(u32(out.shape[0]), 1) - 1)
    end = parts if exists else u32(0)
    high, mass = f32(LOWEST), f32(0)
    held_columns = lane_columns(values, target.warp_size, 1)
    state = [f32(0) for _ in held_columns]
    for first in range(warp.index() * u32(depth), end, u32(groups * depth)):
        places = [min(first + j, end - 1) for j in range(depth)]
        scores = [stats[batch, head, row, at, 0] * f32(LOG2_E) for at in places]
        masses = [stats[batch, head, row, at, 1] for at in places]
        held = [
            lane_values(states, None, batch, head, row * parts + at, held_columns, values, target.warp_size)
            for at in places
        ]
        shares = [math.where(first + j < end, x, f32(0)) for j, x in enumerate(masses)]
        high, mass, state = include_keys(high, mass, state, scores, shares, held)
    high, mass, columns, sums = join_groups(high, mass, state, values, groups, target.warp_size, 1)
    if exists:
        for column, x in zip(columns, sums, strict=False):
            if column < u32(values):
                store_result(q, k, v, out, batch, head, row, column, scale, x / mass, causal)
