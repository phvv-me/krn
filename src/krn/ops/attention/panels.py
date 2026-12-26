"""Fused sparse attention for eight query rows with common keys.

Each warp computes K @ Q.T for 16 keys and eight queries. Transposing the
probabilities within registers lets V.T @ P use the same lane assignment.
"""

from ... import Kernel, Tensor, block, kernel, math, static_assert, warp
from ...la.sparse.rows import PackedRows, checked_span, group_slot
from ...lang.guards import mark_guard
from ...lang.nv.instructions import movmatrix
from ...types import L, f32, fp, i64, u1, u32
from .constants import LOWEST
from .panel_merge import finish, finite_panel
from .registers import along, rest, rounded
from .sparse import key_tiles
from .stream import adjust, allowed


@kernel
def pair[F: fp](x: Tensor[F, L[4]], coord: tuple[u32, u32], row: u32, column: u32) -> u32:
    b, h = coord
    return along(x, b, h, row, column) if column < u32(x.shape[3]) else u32(0)


@kernel
def dot[F: fp](
    query: list[u32],
    k: Tensor[F, L[4]],
    tile: tuple[tuple[u32, u32], u32, int],
    keys: tuple[u32, u32],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
) -> tuple[f32, f32, f32, f32]:
    coord, column, depth = tile
    left, right = keys
    scores = (f32(0), f32(0), f32(0), f32(0))
    for i in [j for j in range(depth)]:
        feature = column + i * 16
        fragment = (
            pair(k, coord, left, feature),
            pair(k, coord, right, feature),
            pair(k, coord, left, feature + 8),
            pair(k, coord, right, feature + 8),
        )
        scores = product(fragment, (query[2 * i], query[2 * i + 1]), scores)
    return scores


@kernel
def active_panel(live: list[bool], skip_empty: bool) -> bool:
    """Vote on all eight rows and sixteen keys before loading K and V."""
    if not skip_empty:
        return True
    return warp.ballot(live[0] or live[1] or live[2] or live[3]) != 0


@kernel
def column_peak(value: f32) -> f32:
    for shift in [4, 8, 16]:
        value = max(value, warp.shfl_xor(value, shift))
    return value


@kernel
def column_sum(value: f32) -> f32:
    for shift in [4, 8, 16]:
        value += warp.shfl_xor(value, shift)
    return value


@kernel
def probability[F: fp](weights: list[f32], v: Tensor[F, L[4]], convert: Kernel[..., u32]) -> tuple[u32, u32]:
    return (
        movmatrix(convert(weights[0], weights[1], v)),
        movmatrix(convert(weights[2], weights[3], v)),
    )


@kernel
def update_panel[F: fp](
    state: list[f32],
    v: Tensor[F, L[4]],
    tile: tuple[tuple[u32, u32], tuple[u32, u32], u32],
    weights: tuple[tuple[u32, u32], tuple[u32, u32], tuple[f32, f32]],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
) -> tuple[f32, f32, f32, f32]:
    coord, keys, column = tile
    major, minor, prior = weights
    left, right = keys
    fragment = (
        movmatrix(pair(v, coord, left, column)),
        movmatrix(pair(v, coord, left, column + 8)),
        movmatrix(pair(v, coord, right, column)),
        movmatrix(pair(v, coord, right, column + 8)),
    )
    current = (state[0] * prior[0], state[1] * prior[1], state[2] * prior[0], state[3] * prior[1])
    return product(fragment, minor, product(fragment, major, current))


@kernel
def shared_panels[F: fp, M: fp, O: fp, B: fp](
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
    filtered: bool,
    biased: bool,
    triangular: bool,
    heads_per_kv: int,
    parts: int,
    depth: int,
    panels: int,
    side: int,
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    height: int,
    interleaved: bool,
    skip_empty: bool,
    marks=0,
    observe=False,
) -> None:
    static_assert(
        height == 8 and (side == 1 or side == 2 or side == 4 or side == 8 or side == 16), "need eight matching rows"
    )
    static_assert(parts > 0 and panels > 0 and depth > 0 and heads_per_kv > 0, "empty panel or head group")
    b, h, first = block.index().z, block.index().y, i64(block.index().x) * 8
    tid = block.thread_rank()
    g, column, part = tid % 32 // 4, 2 * (tid % 4), tid // 32
    coord = (b, h // heads_per_kv)
    begin, end, shared = checked_span(mask, first, height, side, parts)
    ready = shared
    if shared:
        query = [pair(q, (b, h), u32(first) + g, column + j * 8) for j in range(depth * 2)]
        peaks = [f32(LOWEST), f32(LOWEST)]
        masses = [f32(0), f32(0)]
        states = [f32(0) for _ in range(panels * 4)]
        for start in range(begin + i64(part) * 16, end, parts * 16):
            pos = start + i64(g)
            left, lo = mask.locate(first, min(pos, end - 1))
            right, hi = mask.locate(first, min(pos + 8, end - 1))
            keys = (u32(left), u32(right))
            slots = (lo, hi)
            live = [
                pos + i // 2 * 8 < end
                and allowed(
                    mask,
                    keep,
                    mask_mod,
                    (
                        i64(b),
                        i64(h),
                        first + i64(column + i % 2),
                        i64(keys[i // 2]),
                        group_slot(slots[i // 2], i64(column + i % 2), end - begin, side, interleaved),
                    ),
                    (filtered, triangular),
                )
                for i in range(4)
            ]
            if active_panel(live, skip_empty):
                scores = dot(query, k, (coord, column, depth), keys, product)
                logits = [
                    adjust(
                        scores[i] * scale,
                        bias,
                        score_mod,
                        i64(b),
                        i64(h),
                        first + i64(column + i % 2),
                        i64(keys[i // 2]),
                        biased,
                    )
                    if live[i]
                    else f32(-math.inf)
                    for i in range(4)
                ]
                high = [max(peaks[j], column_peak(max(logits[j], logits[j + 2]))) for j in range(2)]
                prior = [math.exp(peaks[j] - high[j]) for j in range(2)]
                weights = [math.exp(logits[j] - high[j % 2]) for j in range(4)]
                peaks = high
                masses = [math.fma(masses[j], prior[j], column_sum(weights[j] + weights[j + 2])) for j in range(2)]
                major, minor = probability(weights, v, rounded), probability(weights, v, rest)
                updated = [
                    update_panel(
                        states[i * 4 : (i + 1) * 4], v, (coord, keys, column + i * 16), (major, minor, prior), product
                    )
                    for i in range(panels)
                ]
                states = [updated[j // 4][j % 4] for j in range(panels * 4)]
        ready = finite_panel(states)
        if ready:
            finish(out, (b, h, first), (peaks, masses), states, (parts, panels))
    if observe:
        mark_guard(marks, ready)
        if not ready:
            mark_guard(marks, shared, 1, 1)
    if not ready:
        for offset in range(i64(part), height, parts):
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
                1,
                1,
                (depth + 1) // 2,
                (panels + 1) // 2,
                height,
                offset,
            )
