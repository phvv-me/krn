"""Full attention with SMEM panels and per-row peaks from TMEM."""

from itertools import pairwise
from time import perf_counter_ns
from typing import Literal

from ... import (
    Blocks,
    Feature,
    Kernel,
    Matrix,
    T,
    Tensor,
    Vector,
    block,
    kernel,
    math,
    shared_array,
    static_assert,
    thread,
)
from ...lang import nv
from ...lang.nv import mbarrier, tcgen05
from ...structure import Decision, structure
from ...types.numbers.floating import name_of
from ..candidates import Declined
from ..held import selected
from ..tiles import grid_limits
from .constants import LOWEST, MAX_WORKSPACE
from .constants import TENSOR_KEYS as KEYS
from .constants import TENSOR_ROWS as ROWS
from .segments import Segments
from .split import partial_states
from .striped import fold, fold_grid
from .tiled import aligned_panel

DEPTH = 16
SKEW_MERGE_ROWS = 1024
type PanelLoad = Literal["scalar", "cp_async"]


@kernel
def coordinates(offset: T.u32) -> tuple[T.u32, T.u32]:
    """Decode adjacent 8 by 8 cores in a 16-column panel."""
    return offset // 128 * 8 + offset % 64 // 8, offset // 64 % 2 * 8 + offset % 8


@kernel
def stage_vectors[F: T.fp, I: T.Integer](
    src: Tensor[F, Literal[4]],
    tile: Vector[F],
    origin: tuple[T.i32, T.u32, I, int],
    shape: tuple[int, int, bool, int],
    transpose: bool,
) -> None:
    """Copy 16 bytes per lane into contiguous 8 by 8 SMEM cores."""
    batch, head, first, depth = origin
    rows, panels, bounded, limit = shape
    for i in range(panels * rows * DEPTH // (8 * ROWS)):
        vector = block.thread_rank() + T.u32(i) * block.num_threads()
        if transpose:
            token = vector // rows * 8 + vector % 8
            feature = vector % rows // 8 * 8
        else:
            token, col = coordinates(vector * 8 % (rows * DEPTH))
            feature = vector // (rows * 2) * DEPTH + col
        index = min(T.i64(token), limit - 1) if bounded else token
        nv.cp_async(tile[vector * 8], src[batch, head, first + index, depth + feature], 16)
    nv.cp_async_commit_group()


@kernel
def stage_panel[F: T.fp, I: T.Integer](
    src: Tensor[F, Literal[4]],
    tile: Vector[F],
    origin: tuple[T.i32, T.u32, I, int],
    shape: tuple[int, int, bool, int],
    transpose: bool,
) -> None:
    """Stage a panel at a four-axis origin. A bounded panel repeats its last live token."""
    batch, head, first, depth = origin
    rows, panels, bounded, limit = shape
    for i in range(panels * rows * DEPTH // ROWS):
        offset = block.thread_rank() + T.u32(i) * block.num_threads()
        panel = offset // (rows * DEPTH) if panels > 1 else 0
        row, col = coordinates(offset % (rows * DEPTH) if panels > 1 else offset)
        token = panel * DEPTH + col if transpose else row
        index = min(T.i64(token), limit - 1) if bounded else token
        feature = row if transpose else panel * DEPTH + col
        tile[offset] = src[batch, head, first + index, depth + feature]


@kernel
def issue[F: T.fp](
    control: tuple[Vector[T.u32], Vector[T.u64]],
    left: Vector[F],
    right: Vector[F],
    product: tuple[int, bool],
    shape: tuple[int, int, bool, bool],
) -> None:
    """Publish SMEM and commit one chain of products into the same TMEM accumulator."""
    slot, bar = control
    descriptor, accumulate = product
    panels, width, separated, vectors = shape
    static_assert(panels >= 1 and panels <= 4, "one to four fragments per MMA group")
    if vectors:
        nv.cp_async_wait_group(0)
    thread.fence_proxy_async()
    tcgen05.fence_before()
    block.sync()
    tcgen05.fence_after()
    if block.thread_rank() == 0:
        for panel in (0, 1, 2, 3)[:panels]:
            base = panel * ROWS * DEPTH
            distance, step = (ROWS * 16, 128) if separated else (128, 256)
            lhs = tcgen05.descriptor(left[base], distance, step)
            col = panel // 2 if separated else panel
            leading, stride = (width * 16, 128) if vectors and separated else (128, 256)
            rhs = tcgen05.descriptor(right[col * width * DEPTH], leading, stride)
            tcgen05.mma(slot[0], lhs, rhs, T.u32(descriptor), accumulate or panel != 0)
        tcgen05.commit(bar[0])


@kernel
def finish(bar: Vector[T.u64], phase: T.u32) -> T.u32:
    """Wait before reading the accumulator or reusing either source."""
    mbarrier.wait_parity(bar[0], phase)
    tcgen05.fence_after()
    block.sync()
    return phase ^ 1


@kernel
def sum16(weights: list[T.f32]) -> T.f32:
    """Sum a 16-element register fragment in four levels."""
    pairs = [weights[j] + weights[j + 8] for j in range(8)]
    quads = [pairs[j] + pairs[j + 4] for j in range(4)]
    return (quads[0] + quads[2]) + (quads[1] + quads[3])


@kernel
def score_tiles[F: T.fp, O: T.fp](
    q: Tensor[F, Literal[4]],
    k: Tensor[F, Literal[4]],
    v: Tensor[F, Literal[4]],
    out: Tensor[O, Literal[4]],
    scale: T.f32,
    scores: int,
    values: int,
    width: int,
    columns: int,
    stats: Tensor[T.f32, Literal[5]] | None,
    table: Matrix[T.i32] | None,
    packed: bool,
    tails: bool,
    split: bool,
    stage: Kernel,
    vectors: bool,
    query_column: int = 2,
    q_panels: int = 0,
    parts: int = 1,
) -> None:
    static_assert(width <= columns, "value panel must fit in TMEM")
    left = shared_array(q.dtype, ROWS * DEPTH * (4 if q_panels > 0 else 1))
    right = shared_array(k.dtype, columns * DEPTH * (2 if q_panels > 0 else 1))
    slot = shared_array(T.u32, 1)
    bar = shared_array(T.u64, 1)
    t = block.thread_rank()
    panels = v.shape[3] // width
    first, column = block.index().x // panels * ROWS, block.index().x % panels * width
    head, layer = block.index().y, block.index().z
    batch, part = layer // parts, layer % parts
    if table is not None and packed:
        entry = first // ROWS if tails else first
        valid = T.i64(table[entry, 0]) if tails else T.i64(ROWS)
        dst = table[entry, 2]
        begin = T.i64(table[entry, 3])
        count = shared_array(T.i32, 1)
        if t == 0:
            count[0] = table[entry, 4]
        block.sync()
        length = T.i64(count[0])
        first = table[entry, query_column]
    else:
        dst, begin, length = first, T.i64(0), T.i64(k.shape[2])
        valid = T.i64(ROWS)
    if split:
        tiles = (length + KEYS - 1) // KEYS
        lower = tiles * T.i64(part) // parts * KEYS
        upper = tiles * (T.i64(part) + 1) // parts * KEYS
        begin += lower
        length = min(length, upper) - lower
    if t < 32:
        tcgen05.alloc(slot[0], columns)
        tcgen05.relinquish()
    if t == 0:
        mbarrier.init(bar[0], 1)
    block.sync()
    tcgen05.fence_after()
    address = slot[0] + (t // 32 << 21)
    peak, mass = LOWEST, T.f32(0.0)
    state = [T.f32(0.0) for _ in range(width)]
    phase = T.u32(0)
    queries = shared_array(q.dtype, ROWS * DEPTH * q_panels) if q_panels > 0 else left
    keys = shared_array(k.dtype, KEYS * DEPTH * q_panels) if q_panels > 0 else right
    if q_panels > 0 and (not split or length > 0):
        stage(q, queries, (batch, head, first, 0), (ROWS, q_panels, tails, valid), transpose=False)
        stage(k, keys, (batch, head, begin, 0), (KEYS, q_panels, tails, length), transpose=False)
    for step in range(0, length, KEYS):
        start = begin + step
        if q_panels > 0:
            issue((slot, bar), queries, keys, (scores, T.u32(0) != 0), (q_panels, KEYS, False, vectors))
            stage(v, right, (batch, head, start, column), (width, 2, tails, length - step), transpose=True)
            phase = finish(bar, phase)
        else:
            for depth in range(0, q.shape[3], DEPTH):
                stage(q, queries, (batch, head, first, depth), (ROWS, 1, False, 0), transpose=False)
                stage(k, keys, (batch, head, start, depth), (KEYS, 1, False, 0), transpose=False)
                issue((slot, bar), queries, keys, (scores, depth != 0), (1, KEYS, False, False))
                phase = finish(bar, phase)
        loaded = tcgen05.load_max(address, KEYS)
        high = max(peak, loaded[0] * scale)
        prior = math.exp(peak - high)
        mass *= prior
        peak = high
        for offset in (0, 16):
            if q_panels == 0:
                stage(v, right, (batch, head, start + offset, column), (width, 1, False, 0), transpose=True)
            base = (offset // DEPTH) * 4 if q_panels > 0 else 0
            weights = [
                math.exp(loaded[offset + 1 + j] * scale - peak) if not tails or step + offset + j < length else T.f32(0)
                for j in range(16)
            ]
            mass += sum16(weights)
            for j, weight in enumerate(weights):
                left[(t + T.u32(base + j // 8) * block.num_threads()) * 8 + j % 8] = weight.to(v.dtype)
            if q_panels == 0:
                issue((slot, bar), left, right, (values, T.u32(offset) != 0), (1, width, True, False))
                phase = finish(bar, phase)
            residual_base = base + 2 if q_panels > 0 else 0
            for j, weight in enumerate(weights):
                residual = weight - weight.to(v.dtype).to(T.f32)
                left[(t + T.u32(residual_base + j // 8) * block.num_threads()) * 8 + j % 8] = residual.to(v.dtype)
            if q_panels == 0:
                issue((slot, bar), left, right, (values, T.u32(1) != 0), (1, width, True, False))
                phase = finish(bar, phase)
        if q_panels > 0:
            issue((slot, bar), left, right, (values, T.u32(0) != 0), (4, width, True, vectors))
            if step + KEYS < length:
                stage(
                    k,
                    keys,
                    (batch, head, start + KEYS, 0),
                    (KEYS, q_panels, tails, length - step - KEYS),
                    transpose=False,
                )
            phase = finish(bar, phase)
        partial = tcgen05.load_columns(address, width)
        state = [state[i] * prior + partial[i] for i in range(width)]
        tcgen05.fence_before()
        block.sync()
    if not tails or T.i64(t) < valid:
        row = dst + t
        if split:
            if stats is not None and column == 0:
                stats[batch, head, row, part, 0] = peak
                stats[batch, head, row, part, 1] = mass
            for i, total in enumerate(state):
                out[batch, head, row * parts + part, column + i] = total
        else:
            for i, total in enumerate(state):
                out[batch, head, row, column + i] = total / mass
    if t < 32:
        tcgen05.dealloc(slot[0], columns)


def _partition(blocks: int, row_heads: int, shortest: int, longest: int) -> tuple[int, str]:
    """Split long keys when few query blocks would run on Thor."""
    tiles = (shortest + KEYS - 1) // KEYS
    if blocks <= 4 and tiles >= 8:
        if row_heads <= 256 and tiles >= 64:
            return 8, "up to 4 blocks, up to 256 row-heads and at least 64 tiles per segment"
        return 4, "up to 4 blocks and at least 8 tiles per segment"
    if blocks <= 16 and tiles >= 64:
        return 2, "up to 16 blocks and at least 64 tiles per segment"
    peak = (longest + KEYS - 1) // KEYS
    if blocks <= 32 and row_heads <= SKEW_MERGE_ROWS and peak >= 16 and longest >= 4 * shortest:
        return 2, f"skew >= 4, peak >= 16 tiles, up to 32 blocks and {SKEW_MERGE_ROWS} row-heads"
    return 1, "whole ranges below split thresholds or above the merge budget"


def _panel_load(load: PanelLoad | None, refusal: str, parts: int, longest: int) -> tuple[bool, str]:
    """Select staging independently of the score and value products."""
    if load is not None:
        if load not in ("scalar", "cp_async"):
            raise Declined("panel load must be scalar or cp_async")
        vectors = load == "cp_async"
        if vectors and refusal:
            raise Declined(refusal)
        return vectors, "explicit"
    if refusal:
        return False, refusal
    short = parts > 1 and longest <= parts * 4 * KEYS
    return not short, "split into at most four tiles per part" if short else "aligned pipeline"


def tensor_mma(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    *,
    causal: bool,
    segments: Segments | None = None,
    value_tile: int | None = None,
    pipeline: bool = False,
    fallback: str | None = None,
    parts: int | None = 1,
    load: PanelLoad | None = None,
) -> None:
    """Compute a full tile per four warps, optionally staging independent QK and PV buffers."""
    start = perf_counter_ns()
    device = q.device
    b, h, rows, depth = q.shape
    wide, tall, deep = grid_limits(device.adapter.limits.max_grid)
    if not device.target.has(Feature.TENSOR_MEMORY_REDUCTION):
        raise Declined("tensor tiles need tcgen05.ld.red")
    tiles = segments.tiles if segments is not None and pipeline else None
    if segments is not None:
        if (
            b != 1
            or not (q.dtype == k.dtype == v.dtype == out.dtype)
            or segments.queries != rows
            or segments.keys != k.shape[2]
            or segments.ordering != "input"
            or k.shape != (1, h, segments.keys, depth)
            or v.shape[:3] != k.shape[:3]
            or out.shape != (1, h, segments.work.rows, v.shape[3])
            or not segments.work.rows
            or (tiles is None and any(n % ROWS for n in segments.q_offsets))
            or any(a == z or (tiles is None and z % KEYS) for a, z in pairwise(segments.kv_offsets))
        ):
            raise Declined("packed tensor tiles need whole input-order segments, equal heads and nonempty KV")
        rows = segments.work.rows if tiles is None else tiles.shape[0] * ROWS
    if causal or not k.shape[2] or not depth or rows % ROWS or (tiles is None and k.shape[2] % KEYS) or depth % DEPTH:
        raise Declined("tensor tiles need full support and complete 128 by 32 by 16 tiles")
    if q.dtype not in (T.f16, T.bf16) or not v.shape[3] or v.shape[3] % 8:
        raise Declined("tensor tiles need half inputs and whole eight-column value panels")
    widths = (64, 32, 16, 8)
    if value_tile is None:
        width = next(w for w in widths if v.shape[3] % w == 0)
    elif type(value_tile) is int and value_tile in widths and v.shape[3] % value_tile == 0:
        width = value_tile
    else:
        raise Declined(f"value_tile must divide the value width and be one of {widths}")
    columns = max(KEYS, width)
    passes = v.shape[3] // width
    blocks = rows // ROWS * passes
    shortest = min(end - start for start, end in pairwise(segments.kv_offsets)) if segments else k.shape[2]
    longest = segments.work.longest if segments else k.shape[2]
    policy = "explicit"
    if parts is None:
        parts, policy = _partition(b * h * blocks, b * h * out.shape[2], shortest, longest)
    if type(parts) is not int or parts not in (1, 2, 4, 8):
        raise Declined("tensor tiles require one, two, four or eight key partitions")
    if blocks > wide or h > tall or b * parts > deep:
        raise Declined("tensor tiles exceed the device grid limits")
    pairs = segments.work.slots if segments else rows * k.shape[2]
    panels = b * h * passes * (pairs // (ROWS * KEYS))
    if segments is not None and tiles is not None:
        panels = h * passes * segments.ranges.tile_count(ROWS, KEYS)
    qk = depth // DEPTH
    pv = 2 * (KEYS // DEPTH)
    if type(pipeline) is not bool:
        raise Declined("pipeline must be a boolean")
    if pipeline and depth > 64:
        raise Declined("staged Q and K need at most 64 features")
    refusal = ""
    if not pipeline or width < 32:
        refusal = "vector copies need a pipeline and at least 32 columns per value panel"
    elif not all(aligned_panel(x) and x.shape[-1] == 64 for x in (q, k, v)):
        refusal = "vector copies need 16-byte aligned contiguous rows of 64 half words"
    vectors, panel_policy = _panel_load(load, refusal, parts, longest)
    stage = stage_vectors if vectors else stage_panel
    waits = 2 if pipeline else qk + pv
    storage = (ROWS + KEYS) * qk + ROWS * pv + columns * 2 if pipeline else ROWS + columns
    shared_bytes = 2 * storage * DEPTH + 12 + (4 if segments else 0)
    limit = device.adapter.limits.shared_memory_per_block
    if limit is not None and shared_bytes > limit:
        raise Declined("tensor attention staging exceeds shared memory")
    table = tiles if tiles is not None else segments.table if segments else None
    workspace = 4 * b * h * out.shape[2] * parts * (v.shape[3] + 2) if parts > 1 else 0
    if workspace > MAX_WORKSPACE:
        raise Declined("split tensor attention needs more than 16 MiB of temporary storage")
    folded = fold_grid(out, parts)
    with selected(
        start,
        Decision(
            operands=tuple(structure(x) for x in (q, k, v))
            + ((structure(table),) if isinstance(table, Tensor) else ()),
            target=device.target.arch,
            mode="auto" if fallback else "pinned",
            operation="attention",
            algorithm="tensor_memory",
            output_dtype=name_of(out.dtype),
            order=(score_tiles.name, fallback) if fallback else (score_tiles.name,),
            refused=(),
            policy="packed pipeline with per-segment bounds"
            if fallback
            else "full score tiles with per-lane TMEM maxima",
            implementation=score_tiles.name,
            bodies=(coordinates.name, stage.name, issue.name, finish.name, sum16.name, score_tiles.name)
            + ((folded[0].name,) if folded else ()),
            parameters=(
                *(
                    (
                        *segments.parameters(),
                        ("row_heads", segments.work.rows * h),
                        ("minimum_row_heads", segments.minimum_row_heads if fallback else 0),
                        ("bounded_tiles", int(tiles is not None)),
                        ("padded_queries", rows - segments.work.rows),
                        ("padded_pairs", panels * ROWS * KEYS - h * passes * pairs),
                        ("heads_per_kv", 1),
                        ("causal", 0),
                        ("scale", repr(depth**-0.5)),
                        ("query_width", depth),
                        ("value_width", v.shape[3]),
                        ("value_tail", 0),
                    )
                    if segments
                    else (("broadcast_q", 0),)
                ),
                ("segments", segments.batches if segments else 0),
                ("query_column", 1 if segments and segments.shared else 2),
                ("row_tile", ROWS),
                ("key_tile", KEYS),
                ("depth_tile", DEPTH),
                ("threads", ROWS),
                ("value_tile", width),
                ("value_tile_policy", "largest divisor" if value_tile is None else "explicit"),
                ("score_passes", passes),
                ("value_panels", passes),
                ("grid_blocks", b * h * blocks * parts),
                ("parts", parts),
                ("partition_policy", policy),
                ("shortest_keys", shortest),
                ("unsplit_blocks", b * h * blocks),
                ("partition", "balanced key tiles" if parts > 1 else "whole sequence"),
                ("merge", folded[0].name if folded else "none"),
                ("workspace_bytes", workspace),
                ("workspace_limit", MAX_WORKSPACE),
                ("score_tiles", panels),
                ("qk_mmas", panels * qk),
                ("pv_mmas", panels * pv),
                ("pipeline", int(pipeline)),
                ("query_preload", int(pipeline)),
                ("panel_load", "cp_async" if vectors else "scalar"),
                ("panel_policy", panel_policy),
                ("vector_eligible", int(not refusal)),
                ("value_major", "N" if vectors else "K"),
                ("overlap", "V during QK, next K during PV" if pipeline else "none"),
                ("qk_mmas_per_commit", qk if pipeline else 1),
                ("pv_mmas_per_commit", pv if pipeline else 1),
                ("mma_waits_per_tile", waits),
                ("block_syncs_per_tile", 2 * waits + 1),
                ("products", "tcgen05.mma QK, PV with weight residual"),
                ("shared_bytes", shared_bytes),
                ("tmem_columns", columns),
                ("peak", "tcgen05.ld.red.max"),
                ("mass_reduction", "two 16-key trees per tile"),
                ("accumulator", "f32"),
            ),
        ),
    ):
        desc = tcgen05.instruction(ROWS, KEYS, q.dtype)
        weighted = tcgen05.instruction(ROWS, width, q.dtype, transpose_b=vectors)
        ranges = dst, stats = partial_states(out, parts)
        args = (q, k, v, dst, depth**-0.5, desc, weighted, width, columns)
        launch = Blocks(blocks, h, b * parts, threads=ROWS)
        score_tiles(
            *args,
            stats,
            table,
            segments is not None,
            tiles is not None,
            parts > 1,
            stage,
            vectors,
            1 if segments and segments.shared else 2,
            qk if pipeline else 0,
            parts,
            launch=launch,
        )
        fold((q, k, v), ranges, out)
