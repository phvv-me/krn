"""Fused attention over token-major Q, K and V with independent sequence boundaries."""

from time import perf_counter_ns

from ... import Blocks, Kernel, Matrix, Tensor, block, kernel, math
from ...facts.targets import NV
from ...la.sparse import lane_sum
from ...runtime.api import place
from ...structure import Decision, structure
from ...types import L, bf16, f16, f32, fp, i32, i64
from ...types.numbers.floating import name_of
from .. import modifiers
from ..candidates import Declined
from ..general import General
from ..held import held, selected
from ..modifiers import Modifier
from ..row_schedule import Split, partition_rows, shared_allocation, spare_warps, statistic_padding
from .constants import LOWEST
from .segments import Ranges, Segments
from .sparse import fold_warps, unchanged, visible
from .tensor_memory import score_tiles, tensor_mma


@kernel
def segmented[F: fp, O: fp](
    q: Tensor[F, L[3]],
    k: Tensor[F, L[3]],
    v: Tensor[F, L[3]],
    rows: Matrix[i32],
    out: Tensor[O, L[3]],
    scale: f32,
    modify: Kernel[..., f32],
    keep: Kernel[..., bool],
    shared=False,
    causal=False,
    heads: int = 1,
    group: int = 1,
    parts: int = 1,
    columns: int = 1,
    depth: int = 0,
    aligned=False,
) -> None:
    task, h = i64(block.index().x), i64(block.index().y)
    b, i, dst = i64(rows[task, 0]), i64(rows[task, 1]), i64(rows[task, 2])
    base, count = i64(rows[task, 3]), i64(rows[task, 4])
    src, head = i if shared else dst, h // heads
    lane, part = block.thread_rank() % group, block.thread_rank() // group
    end = min(count, i + 1) if causal else count
    query = [q[src, h, lane + d * group].to(f32) for d in range(depth)] if depth else []
    for start in range(0, v.shape[2], group * columns):
        high, mass = f32(LOWEST), f32(0)
        weighted = [f32(0) for _ in range(columns)]
        for j in range(i64(part), end, parts):
            if keep(b, h, i, j):
                dot = f32(0)
                if depth:
                    for stripe, x in enumerate(query):
                        dot = math.fma(x, k[base + j, head, lane + stripe * group].to(f32), dot)
                else:
                    for d in range(lane, q.shape[2], group):
                        dot = math.fma(q[src, h, d].to(f32), k[base + j, head, d].to(f32), dot)
                score = modify((lane_sum(dot) if group > 1 else dot) * scale, b, h, i, j)
                if score != -math.inf:
                    peak = max(high, score)
                    prior, weight = math.exp(high - peak), math.exp(score - peak)
                    high, mass = peak, mass * prior + weight
                    samples = [
                        v[base + j, head, start + lane + c * group].to(f32)
                        if aligned or start + lane + c * group < v.shape[2]
                        else f32(0)
                        for c in range(columns)
                    ]
                    weighted = [math.fma(weight, samples[c], weighted[c] * prior) for c in range(columns)]
        if parts > 1:
            high, mass, weighted = fold_warps(part, lane, high, mass, weighted, parts, columns)
        if part == 0:
            for c, total in enumerate(weighted):
                feature = start + lane + c * group
                if feature < v.shape[2]:
                    out[dst, h, feature] = total / (mass if mass > 0 else 1.0)


def jagged[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    layout: Segments,
    causal: bool,
    scale: float | None,
    score_mod: Modifier[S] | None,
    mask_mod: Modifier[M] | None,
    lanes: int | None,
    out: Tensor | None = None,
) -> Tensor:
    if not isinstance(layout, Segments):
        raise TypeError("attn segments must be prepared with nn.segments")
    given = () if out is None else (out,)
    how = (causal, scale, score_mod, mask_mod, lanes)
    return _run(q, k, v, layout.table, layout.tiles, layout.ranges, layout.ordering, *how, *given)


@General
def _try_tiles(q: Tensor, k: Tensor, v: Tensor, out: Tensor, layout: Segments) -> str | None:
    """Return a reason when the portable schedule should run instead."""
    return f"portable dispatch on {q.device.target.arch} or graph capture"


@_try_tiles.on(NV["110a"], label="pipelined")
def _pipelined(q: Tensor, k: Tensor, v: Tensor, out: Tensor, layout: Segments) -> str | None:
    if q.shape[2] != 64 or v.shape[2] != 64:
        return "packed pipeline measured at query and value width 64"
    if layout.work.rows * q.shape[1] < layout.minimum_row_heads:
        return f"packed pipeline needs at least {layout.minimum_row_heads} query rows across heads"
    if not all(x.layout.row_major and x.layout.contiguous for x in (q, k, v)):
        return "packed pipeline requires contiguous token-major inputs"

    def view(x: Tensor) -> Tensor:
        return x.reshape(1, *x.shape).transpose(0, 2, 1, 3)

    try:
        tensor_mma(
            view(q),
            view(k),
            view(v),
            view(out),
            causal=False,
            segments=layout,
            pipeline=True,
            parts=None,
            fallback=segmented.name,
        )
    except Declined as error:
        return str(error)
    return None


@held
def _run[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    table: Tensor,
    tiles: Tensor | None,
    ranges: Ranges,
    ordering: str,
    causal: bool,
    scale: float | None,
    score_mod: Modifier[S] | None,
    mask_mod: Modifier[M] | None,
    lanes: int | None,
    out: Tensor | None = None,
) -> Tensor:
    start = perf_counter_ns()
    layout = Segments(table, ranges, ordering, tiles)
    operands = (q, k, v, table, *(() if tiles is None else (tiles,)), *(() if out is None else (out,)))
    device = place(operands)
    if any(len(x.shape) != 3 for x in (q, k, v)):
        raise ValueError("packed sequences require [tokens, heads, features]")
    queries, heads, width = q.shape
    keys, kv_heads, values = v.shape
    if (
        queries != layout.queries
        or keys != layout.keys
        or k.shape != (keys, kv_heads, width)
        or min(width, values, kv_heads, heads) < 1
        or heads % kv_heads
    ):
        raise ValueError("Q, K and V shapes must match segment totals, feature widths and head groups")
    if q.dtype not in (f16, bf16, f32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("packed sequences require matching f16, bf16 or f32")
    modify = unchanged if score_mod is None else score_mod
    keep = visible if mask_mod is None else mask_mod
    work = layout.work
    room = spare_warps(device.adapter.limits.compute_units or 0, work.rows * heads)
    plan = partition_rows(device.target, work, lanes, Split(room=room))
    if out is None:
        out = device._empty(q.dtype, work.rows, heads, values)
    elif out.shape != (work.rows, heads, values) or out.dtype != q.dtype:
        wanted, given = f"{name_of(q.dtype)}{[work.rows, heads, values]}", f"{name_of(out.dtype)}{[*out.shape]}"
        raise TypeError(f"attn writes {wanted}, and `out` is {given}")
    if lanes is not None:
        reason = "explicit lane count"
    elif causal or score_mod is not None or mask_mod is not None:
        reason = "causal or modified scores require per-key evaluation"
    elif scale is not None:
        reason = "packed pipeline uses the default scale"
    else:
        reason = _try_tiles(q, k, v, out, layout)
        if reason is None:
            return out
    group = 1 if plan.lanes == 1 else plan.warp
    columns = min(4, (values + group - 1) // group)
    depth = width // group if width % group == 0 and width <= group * 4 else 0
    aligned = values % (columns * group) == 0
    grid = Blocks(work.rows, heads, threads=plan.lanes)
    padding = statistic_padding(plan.parts)
    shared = 4 * plan.parts * (group * columns + 2) if plan.parts > 1 else 0
    factor = width**-0.5 if scale is None else scale
    with selected(
        start,
        Decision(
            operands=tuple(structure(x) for x in (q, k, v, layout.table)),
            target=device.target.arch,
            mode="pinned" if lanes is not None else "auto",
            operation="attention",
            algorithm="online",
            output_dtype=name_of(q.dtype),
            order=(segmented.name,),
            refused=((score_tiles.name, reason),),
            policy=plan.policy,
            implementation=segmented.name,
            bodies=(modifiers.name(modify), modifiers.name(keep)),
            parameters=(
                *device.target.adoption("attention"),
                *layout.parameters(),
                ("row_heads", work.rows * heads),
                ("minimum_row_heads", layout.minimum_row_heads if device.target.rules("attention") == "sm_110a" else 0),
                *plan.parameters(),
                ("causal", int(causal)),
                ("scale", repr(factor)),
                ("heads_per_kv", heads // kv_heads),
                ("score_passes", (values + group * columns - 1) // (group * columns)),
                ("columns_per_lane", columns),
                ("query_preload", int(depth > 0)),
                ("value_tail", int(not aligned)),
                ("query_width", width),
                ("value_width", values),
                ("score_mod", modifiers.name(modify)),
                *modifiers.bindings("score_mod", modify),
                ("mask_mod", modifiers.name(keep)),
                *modifiers.bindings("mask_mod", keep),
                *grid.parameters(),
                *shared_allocation(shared, padding),
            ),
        ),
    ):
        if work.rows:
            segmented(
                q,
                k,
                v,
                layout.table,
                out,
                factor,
                modify,
                keep,
                layout.shared,
                causal,
                heads // kv_heads,
                group,
                plan.parts,
                columns,
                depth,
                aligned,
                launch=grid,
            )
        return out
