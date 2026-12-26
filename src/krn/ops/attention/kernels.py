from ... import Matrix, T, Tensor, Tile, arange, block, cg, full, items, kernel, math, pipelined, zeros
from ...math import exp
from ...types.numbers.floating import f32, fp
from ..tiles import coordinates, split_index
from .constants import TILE


@kernel
def soften(scores: Tile[f32], peak: Tile[f32], mass: Tile[f32], weighted: Tile[f32]) -> tuple[Tile[f32], ...]:
    next_peak = math.max(peak, scores.pad[0, 0](-math.inf).max(axis=1, keepdims=True))
    previous = exp(peak - next_peak)
    weights = exp(scores - next_peak)
    return next_peak, mass * previous + weights.sum(axis=1, keepdims=True), weighted * previous, weights


@kernel
def prefill[F: fp](
    q: Tensor[F, T.L[4]],
    kt: Tensor[F, T.L[4]],
    v: Tensor[F, T.L[4]],
    out: Tensor[F, T.L[4]],
    scale: f32,
    stages: int,
    first: T.i64,
    high=TILE,
    wide=TILE,
    step=TILE,
    deep=TILE,
    causal=False,
) -> None:
    col_tiles = (v.shape[3] + wide - 1) // wide
    row_tiles = (q.shape[2] + high - 1) // high
    tx, ty, group = coordinates(first, col_tiles, row_tiles)
    batch, head = split_index(group, q.shape[1])
    row, col = ty * high, tx * wide
    peak = full(f32, -math.inf, high, 1)
    mass = zeros(f32, high, 1)
    weighted = zeros(f32, high, wide)
    for key in range(0, min(v.shape[2], row) if causal else v.shape[2], step):
        scores = zeros(f32, high, step)
        for features in pipelined(q.shape[3], deep, stages=stages):
            scores += q[batch, head, row : row + high, features] @ kt[batch, head, features, key : key + step]
        positions = arange(step, 1, rank=2, start=key)
        scores = math.where(positions < v.shape[2], scores * scale, -math.inf)
        peak, mass, weighted, weights = soften(scores, peak, mass, weighted)
        rounded = weights.to(v.dtype)
        values = v[batch, head, key : key + step, col : col + wide]
        weighted += rounded @ values
        if v.dtype.bits < 32:
            weighted += (weights - rounded.to(f32)).to(v.dtype) @ values
    if causal:
        for key in range(row, min(v.shape[2], row + high), step):
            scores = zeros(f32, high, step)
            for features in pipelined(q.shape[3], deep, stages=stages):
                scores += q[batch, head, row : row + high, features] @ kt[batch, head, features, key : key + step]
            positions = arange(step, 1, rank=2, start=key)
            scores = math.where(positions < v.shape[2], scores * scale, -math.inf)
            scores = math.where(positions <= arange(high, 0, rank=2, start=row), scores, -math.inf)
            peak, mass, weighted, weights = soften(scores, peak, mass, weighted)
            rounded = weights.to(v.dtype)
            values = v[batch, head, key : key + step, col : col + wide]
            finite = (values.to(f32) * 0.0).sum(axis=1).sum() == 0.0
            values = math.where(math.isfinite(values), values, 0.0)
            weighted += rounded @ values
            if v.dtype.bits < 32:
                weighted += (weights - rounded.to(f32)).to(v.dtype) @ values
            for index in range(key, key if finite else min(key + step, v.shape[2])):
                fraction = math.where(positions == index, weights, zeros(f32, high, step)).sum(axis=1, keepdims=True)
                value = v[batch, head, index, col : col + wide].to(f32)
                reached = (arange(high, 0, rank=2, start=row) >= index) & ~math.isfinite(value)
                weighted += fraction * math.where(reached, value, 0.0)
    out[batch, head, row : row + high, col : col + wide] = weighted / mass


@kernel
def include(
    high: f32,
    total: f32,
    weighted: f32 | Tile[f32],
    next_high: f32,
    next_total: f32,
    next_weighted: f32 | Tile[f32],
) -> tuple[f32, f32, f32 | Tile[f32]]:
    peak = max(high, next_high)
    prior_scale = exp(high - peak)
    scale = exp(next_high - peak)
    return peak, total * prior_scale + next_total * scale, weighted * prior_scale + next_weighted * scale


@kernel
def attend[F: fp, S: fp](
    q: Tensor[F, T.L[4]],
    k: Tensor[F, T.L[4]],
    v: Tensor[F, T.L[4]],
    states: Tensor[S, T.L[5]],
    stats: Tensor[f32, T.L[5]],
    scale: f32,
    chunk: int,
    causal=False,
) -> None:
    for b, h, row, part in items(q.shape[0], q.shape[1], q.shape[2], states.shape[3]):
        begin = part * chunk
        query = q[b, h, row, :].to(f32)
        high = (query * k[b, h, begin, :].to(f32)).sum() * scale
        total = 1.0
        weighted = v[b, h, begin, :].to(f32)
        end = min(begin + chunk, k.shape[2])
        if causal:
            end = min(end, row + 1)
        for key in range(begin + 1, end):
            score = (query * k[b, h, key, :].to(f32)).sum() * scale
            high, total, weighted = include(high, total, weighted, score, 1.0, v[b, h, key, :].to(f32))
        if states.shape[3] > 1:
            stats[b, h, row, part, 0] = high
            stats[b, h, row, part, 1] = total
            states[b, h, row, part, :] = weighted
        else:
            states[b, h, row, part, :] = weighted / total


@kernel
def merged(
    states: Tensor[f32, T.L[5]], stats: Tensor[f32, T.L[5]], b: int, h: int, row: int, col: int, parts: int
) -> f32:
    """Normalize a column at the largest of the partitions' peaks."""
    high = stats[b, h, row, 0, 0]
    for part in range(1, parts):
        high = max(high, stats[b, h, row, part, 0])
    scale = exp(stats[b, h, row, 0, 0] - high)
    total = stats[b, h, row, 0, 1] * scale
    weighted = states[b, h, row, 0, col] * scale
    for part in range(1, parts):
        scale = exp(stats[b, h, row, part, 0] - high)
        total += stats[b, h, row, part, 1] * scale
        weighted += states[b, h, row, part, col] * scale
    return weighted / total


@kernel
def merge[F: fp](states: Tensor[f32, T.L[5]], stats: Tensor[f32, T.L[5]], out: Tensor[F, T.L[4]]) -> None:
    for b, h, row, col in items(out):
        out[b, h, row, col] = merged(states, stats, b, h, row, col, states.shape[3])


@kernel
def finite[F: fp](v: Tensor[F, T.L[3]], clean: Tensor[F, T.L[3]], bad: Matrix[T.i32], stack: T.u32, lanes: int) -> None:
    """`v` with 0 for each value that is not finite, and each column's first such key or the key count."""
    group = cg.this_thread_block()
    col, lane = block.index().x, block.thread_rank()
    stack += block.index().y
    first = T.i32(v.shape[1])
    for start in range(0, v.shape[1], lanes):
        key = start + lane
        if key < v.shape[1]:
            value = v[stack, key, col]
            if math.isfinite(value):
                clean[stack, key, col] = value
            else:
                clean[stack, key, col] = 0.0
                first = min(first, key)
    first = group.reduce(first, cg.less)
    if lane == 0:
        bad[stack, col] = first


@kernel
def visible[F: fp](
    q: Tensor[F, T.L[3]],
    k: Tensor[F, T.L[3]],
    v: Tensor[F, T.L[3]],
    bad: Matrix[T.i32],
    out: Tensor[F, T.L[3]],
    scale: f32,
    first: int,
) -> None:
    """Attend again each value of a causal `out` that a value of `v` that is not finite reaches.

    Row `r` of `q` and of `out` is row `first + r` of its matrix."""
    for stack, row, col in items(out):
        if first + row >= bad[stack, col]:
            keys = min(first + row + 1, k.shape[1])
            query = q[stack, row, :].to(f32)
            peak = (query * k[stack, 0, :].to(f32)).sum() * scale
            for key in range(1, keys):
                peak = max(peak, (query * k[stack, key, :].to(f32)).sum() * scale)
            total = exp((query * k[stack, 0, :].to(f32)).sum() * scale - peak)
            weighted = total * v[stack, 0, col].to(f32)
            for key in range(1, keys):
                weight = exp((query * k[stack, key, :].to(f32)).sum() * scale - peak)
                total += weight
                weighted += weight * v[stack, key, col].to(f32)
            out[stack, row, col] = weighted / total


@kernel
def joined[F: fp](high: Tensor[f32, T.L[3]], low: Tensor[f32, T.L[3]], out: Tensor[F, T.L[3]]) -> None:
    for stack, row, col in items(out):
        out[stack, row, col] = high[stack, row, col] + low[stack, row, col]
