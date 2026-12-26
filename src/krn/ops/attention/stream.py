"""Score transformations, feature reductions and bounded attention panels."""

from collections.abc import Iterator

from ... import Kernel, Tensor, Vector, block, kernel, math, shared_array, static_assert, struct, target, warp
from ...la.sparse import PackedRows, lane_sum
from ...lang.nv.words import feature_words
from ...types import Idx, Integer, L, Scalar, f32, fp, i64, u1, u32, u64
from .constants import LOWEST


@struct
class AllKeys:
    """Rows without a packed mask: every key is present, at the slot of its own index."""

    columns: u32

    def keeps(self, slot: Idx) -> bool:
        return True

    def locate(self, i: i64, cursor: i64) -> tuple[i64, i64]:
        return cursor, cursor

    def slots(self, i: i64, first: u32, step: u32) -> Iterator[tuple[Idx, Idx]]:
        for j in range(first, self.columns, step):
            yield j, j

    def warp_slots(self, i: i64, first: u32, step: u32, cooperate) -> Iterator[tuple[Idx, Idx]]:
        yield from self.slots(i, first, step)

    def warp_span(self, i: i64, cooperate) -> tuple[i64, i64]:
        return i64(0), i64(self.columns)


@kernel
def entry[E: Scalar](table: Tensor[E, L[4]], b: i64, h: i64, i: i64, j: i64) -> E:
    """Broadcast singleton axes without expanding the attention table."""
    return table[
        min(b, table.shape[0] - 1), min(h, table.shape[1] - 1), min(i, table.shape[2] - 1), min(j, table.shape[3] - 1)
    ]


@kernel
def allowed[M: fp, I: Integer](
    mask: AllKeys | PackedRows[M],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    predicate: Kernel[..., bool],
    position: tuple[i64, i64, i64, i64, I],
    filters: tuple[bool, bool],
) -> bool:
    """Whether the causal bound, the stored mask, the `keep` table and the predicate all admit a key."""
    b, h, row, key, slot = position
    filtered, triangular = filters
    if triangular and key > row:
        return False
    if not mask.keeps(slot):
        return False
    if filtered and not entry(keep, b, h, row, key):
        return False
    return predicate(b, h, row, key)


@kernel
def adjust[B: fp](
    score: f32,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    modify: Kernel[..., f32],
    b: i64,
    h: i64,
    row: i64,
    key: i64,
    biased=False,
) -> f32:
    if biased:
        score += entry(bias, b, h, row, key).to(f32)
    return modify(score, b, h, row, key)


@kernel
def feature_dot[F: fp, Q: fp, I: Integer, J: Integer](
    query: list[f32],
    keys: Tensor[F, L[4]] | Vector[u64],
    like: Tensor[Q, L[4]] | int,
    position: tuple[i64, i64, i64, I],
    shape: tuple[J, int, int, int],
) -> f32:
    b, head, key, plane = position
    lane, stripe, depth, vector = shape
    partial = f32(0)
    if vector == 4:
        features = feature_words(keys, like, plane + u32(key), (lane, stripe, depth), active=True)
        for i, feature in enumerate(query):
            partial = math.fma(feature, features[i], partial)
    else:
        for i, feature in enumerate(query):
            column = lane + i * stripe
            item = keys[b, head, key, column].to(f32) if i + 1 < depth or column < keys.shape[3] else f32(0)
            partial = math.fma(feature, item, partial)
    return partial


@kernel
def preload_key[M: fp](
    mask: AllKeys | PackedRows[M],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    predicate: Kernel[..., bool],
    position: tuple[i64, i64, i64, i64, i64],
    filters: tuple[bool, bool],
) -> u32:
    """Encode rejected keys before distributing them to the other lanes."""
    b, h, row, cursor, end = position
    key, slot = mask.locate(row, min(cursor, end - 1))
    if cursor < end and allowed(mask, keep, predicate, (b, h, row, key, slot), filters):
        return u32(key)
    return u32(0xFFFFFFFF)


@kernel
def stream_dot[F: fp, I: Integer](
    q: Tensor[F, L[4]], k: Tensor[F, L[4]], position: tuple[i64, i64, i64, i64, i64], lane: I, step: int = 1
) -> f32:
    """Reduce an arbitrary feature width without keeping the query live in registers."""
    b, h, row, head, key = position
    partial = f32(0)
    static_assert(step > 0, "a query stripe must contain at least one feature")
    end = i64(0)
    if step > 1:
        stride = target.warp_size * step
        groups = q.shape[3] // stride
        end = groups * stride
        for group in range(groups):
            base = i64(group) * stride + i64(lane)
            for feature in [base + i * target.warp_size for i in range(step)]:
                partial = math.fma(q[b, h, row, feature].to(f32), k[b, head, key, feature].to(f32), partial)
    for feature in range(end + i64(lane), q.shape[3], target.warp_size):
        partial = math.fma(q[b, h, row, feature].to(f32), k[b, head, key, feature].to(f32), partial)
    return partial


@kernel
def sample_key[F: fp, M: fp, B: fp, I: Integer](
    q_lane: Tensor[F, L[4]] | list[f32],
    depth: int,
    k: Tensor[F, L[4]] | Vector[u64],
    mask: AllKeys | PackedRows[M],
    b: i64,
    h: i64,
    head: i64,
    row: i64,
    lane: I,
    position: i64,
    end: i64,
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    filtered: bool,
    biased: bool,
    triangular: bool,
    preload: bool,
    packed_key=0,
    source=0,
    groups: int = 1,
    vector: int = 1,
    plane=0,
    like=0,
    step: int = 1,
) -> tuple[f32, i64]:
    """Clamp tail loads and mask the score of each absent key."""
    if preload:
        index = warp.shfl(u32(packed_key), source)
        present = index != u32(0xFFFFFFFF)
        key = i64(index) if present else i64(0)
    else:
        key, slot = mask.locate(row, min(position, end - 1))
        present = position < end and allowed(mask, keep, mask_mod, (b, h, row, key, slot), (filtered, triangular))
    shape = (lane, target.warp_size // groups, depth, vector)
    if depth == 0:
        partial = stream_dot(q_lane, k, (b, h, row, head, key), lane, step)
    else:
        partial = feature_dot(q_lane, k, like, (b, head, key, plane), shape)
    dot = lane_sum(partial, groups)
    score = f32(-math.inf)
    if present:
        score = adjust(dot * scale, bias, score_mod, b, h, row, key, biased)
    return score, key


@kernel
def stage_scores[F: fp, M: fp, B: fp](
    query: Tensor[F, L[4]] | list[f32],
    k: Tensor[F, L[4]],
    mask: PackedRows[M],
    scale: f32,
    score_mod: Kernel[..., f32],
    mask_mod: Kernel[..., bool],
    keep: Tensor[u1, L[4]] | f32 | i64 | int,
    bias: Tensor[B, L[4]] | f32 | i64 | int,
    position: tuple[i64, i64, i64, i64],
    span: tuple[i64, i64, i64, i64],
    state: tuple[f32, f32],
    shared: tuple[Vector[f32], Vector[f32], Vector[f32], Vector[u32]],
    filters: tuple[bool, bool, bool, bool],
    parts: int,
    depth: int,
    step: int,
) -> tuple[f32, f32, f32]:
    """Publish a score tile and the scale carrying the preceding numerator into it."""
    b, h, head, row = position
    begin, end, start, first = span
    high, mass = state
    peaks, masses, weights, indices = shared
    filtered, biased, triangular, preload = filters
    tid = block.thread_rank()
    lane, part = tid % target.warp_size, tid // target.warp_size
    peak = high
    saved, index = f32(-math.inf), u32(0)
    packed_key = u32(0)
    if preload:
        cursor = begin + start + i64(tid)
        packed_key = preload_key(mask, keep, mask_mod, (b, h, row, cursor, end), (filtered, triangular))
    for j in range(target.warp_size):
        score, key = sample_key(
            query,
            depth,
            k,
            mask,
            b,
            h,
            head,
            row,
            lane,
            begin + start + i64(part) * target.warp_size + i64(j),
            end,
            scale,
            score_mod,
            mask_mod,
            keep,
            bias,
            filtered,
            biased,
            triangular,
            preload,
            packed_key,
            j,
            step=step,
        )
        if lane == j:
            saved, index = score, u32(key)
        peak = max(peak, score)
    if lane == 0:
        peaks[part] = peak
    block.sync()
    for j in [n for n in range(parts)]:
        peak = max(peak, peaks[j])
    weight = math.exp(saved - peak)
    weights[first + i64(tid)] = weight
    indices[first + i64(tid)] = index if saved != -math.inf else u32(0xFFFFFFFF)
    total = lane_sum(weight)
    if lane == 0:
        masses[part] = total
    block.sync()
    prior = math.exp(high - peak)
    high, mass = peak, mass * prior
    for j in [n for n in range(parts)]:
        mass += masses[j]
    return high, mass, prior


@kernel
def score_panels[F: fp, M: fp, O: fp, B: fp](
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
    depth: int = 1,
    columns: int = 1,
    unroll: int = 4,
    preload=False,
    panels: int = 1,
    step: int = 1,
    retained: int = 0,
    height: int = 1,
    row_offset: i64 | int = 0,
    cooperate=False,
) -> None:
    """Share scores across a bounded panel of value columns. A zero depth streams the query."""
    b, h = i64(block.index().z), i64(block.index().y)
    row = (i64(block.index().x) * height + row_offset) if retained > 0 else i64(block.index().x) // panels
    head = h // heads_per_kv
    tid = block.thread_rank()
    lane = tid % target.warp_size
    static_assert(step > 0, "the dot product needs a positive feature step")
    static_assert(parts > 0 and unroll > 0 and target.warp_size % unroll == 0, "score tile must divide evenly")
    static_assert(depth >= 0 and columns > 0 and panels > 0, "invalid score panel dimensions")
    count = shared_array(i64, 2)
    static_assert(retained >= 0, "invalid score tile count")
    weights = shared_array(f32, (retained if retained > 0 else 1) * parts * target.warp_size)
    masses = shared_array(f32, (parts + 3) // 4 * 4)
    indices = shared_array(u32, (retained if retained > 0 else 1) * parts * target.warp_size)
    factors = shared_array(f32, (retained + 3) // 4 * 4) if retained > 1 else masses
    peaks = shared_array(f32, (parts + 3) // 4 * 4)
    begin, end = mask.warp_span(row, cooperate)
    if tid == 0:
        count[0] = end - begin
    block.sync()
    query = (
        [
            q[b, h, row, lane + i * target.warp_size].to(f32)
            if i + 1 < depth or lane + i * target.warp_size < q.shape[3]
            else f32(0)
            for i in range(depth)
        ]
        if depth > 0
        else q
    )
    fits = retained > 0 and count[0] <= retained * parts * target.warp_size
    mass = f32(0)
    for stripe in range(panels if retained > 0 else 1):
        panel = i64(stripe) if retained > 0 else i64(block.index().x) % panels
        offset = panel * i64(block.num_threads())
        high = f32(LOWEST)
        if not fits:
            mass = f32(0)
        weighted = [f32(0) for _ in range(columns)]
        for start in range(0, count[0], parts * target.warp_size):
            first = i64(start) if retained > 1 and fits else i64(0)
            tile = first // (parts * target.warp_size)
            if retained == 0 or stripe == 0 or not fits:
                high, mass, prior = stage_scores(
                    query,
                    k,
                    mask,
                    scale,
                    score_mod,
                    mask_mod,
                    keep,
                    bias,
                    (b, h, head, row),
                    (begin, end, start, first),
                    (high, mass),
                    (peaks, masses, weights, indices),
                    (filtered, biased, triangular, preload),
                    parts,
                    depth,
                    step,
                )
                if retained > 1:
                    if tid == 0:
                        factors[tile] = prior
                    block.sync()
            else:
                prior = factors[tile] if retained > 1 else f32(1)
            weighted = [x * prior for x in weighted]
            for base in range(0, parts * target.warp_size, unroll):
                for j in [n for n in range(unroll)]:
                    weight, col = weights[first + base + j], indices[first + base + j]
                    values = [
                        v[b, head, col, offset + i64(tid) + i * panels * i64(block.num_threads())].to(f32)
                        if (i + 1 < columns or offset + i64(tid) + i * panels * i64(block.num_threads()) < v.shape[3])
                        and col != u32(0xFFFFFFFF)
                        else f32(0)
                        for i in range(columns)
                    ]
                    weighted = [math.fma(weight, values[i], weighted[i]) for i in range(columns)]
            block.sync()
        for i, value in enumerate(weighted):
            d = offset + i64(tid) + i * panels * i64(block.num_threads())
            if d < v.shape[3]:
                out[b, h, row, d] = value / (mass if mass > 0 else 1.0)
