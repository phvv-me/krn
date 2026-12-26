"""Symmetric row products, with one authoritative triangle of the addend."""

from collections.abc import Mapping
from contextlib import nullcontext
from math import isfinite
from time import perf_counter_ns
from typing import Literal

import numpy as np

from ... import (
    Blocks,
    Kernel,
    Matrix,
    T,
    Tensor,
    Vector,
    block,
    cg,
    items,
    kernel,
    math,
    shared_array,
    static_assert,
    tracing,
    warp,
)
from ..._internals.arithmetic import ceildiv
from ...errors import TargetError
from ...facts.targets import NV, Apple, Dtype, Feature
from ...la.sparse import Bsr, Coo, Csr, Ell, OrderedCoo, PackedRows
from ...la.sparse.rows import SUPPORT_ROWS, UNKNOWN_PERCENT, check_tiles, common_rows, longest_row
from ...lang.guards import mark_lanes
from ...lang.nv.fragments import bfloats, halves
from ...math.core._two_sum import _two_sum
from ...quantization import MXFP4, MXFP8, NVFP4, Residuals
from ...runtime.constants import SPARE_BYTES
from ...runtime.held_calls import active
from ...structure import Constraint, Decision, structure
from ...types.numbers.floating import name_of
from ..guards import guarded
from ..held import held, private_workspace, selected
from ..launch import Launch
from ..verification import BlockErrors, block_errors
from .arguments import call_device
from .gram import (
    FOLDED_ROWS,
    _ell_value,
    _grouped_triangle,
    _short_value,
    _triangle,
    check_pairs,
    gram_bsr,
    gram_ell,
    gram_panels,
    gram_rows,
    store_symmetric,
    symmetric_value,
)
from .integer_gram import integer_gram, integer_stages
from .scaled_gram import (
    PANELS,
    Scaled,
    gram_output,
    packed_gram,
    packing_group,
    packing_parameters,
    panel_group,
    scaled_gram,
    word_parameters,
)
from .scaled_rows import ScaledRows, gram

type Input = Tensor | PackedRows | Coo
_FLOATS = (T.f8e4m3fn, T.f8e5m2, T.f16, T.bf16, T.f32)


@kernel
def _rounded[V: T.fp, C: T.fp, R: T.fp](value: V, compute: type[C], correction: type[R], correct: bool) -> T.f32:
    high = value.to(compute).to(T.f32)
    if correct:
        high += (value.to(T.f32) - high).to(correction).to(T.f32)
    return high


@kernel
def _accumulate[A: T.fp](a: A, b: A, total: A, loss: A, compensate: bool) -> tuple[A, A]:
    if compensate:
        product = a * b
        value, error = _two_sum(total, product)
        loss += error + math.fma(a, b, -product)
    else:
        value = math.fma(a, b, total)
    return value, loss


@kernel
def _dense[F: T.fp, C: T.fp, R: T.fp, A: T.fp](
    x: Matrix[F],
    i: T.i64,
    j: T.i64,
    compute: type[C],
    correction: type[R],
    correct: bool,
    acc: type[A],
    compensate=False,
) -> tuple[A, A]:
    total, loss = acc(0), acc(0)
    for k in range(x.shape[1]):
        left = _rounded(x[i, k], compute, correction, correct)
        right = _rounded(x[j, k], compute, correction, correct)
        total, loss = _accumulate(left.to(acc), right.to(acc), total, loss, compensate)
    return total, loss


@kernel
def _unordered[F: T.fp, C: T.fp, R: T.fp, A: T.fp](
    x: PackedRows[F],
    i: T.i64,
    j: T.i64,
    compute: type[C],
    correction: type[R],
    correct: bool,
    acc: type[A],
    compensate=False,
) -> tuple[A, A]:
    total, loss = acc(0), acc(0)
    start, end = x.span(j)
    for k, a in x.row(i):
        left = _rounded(a, compute, correction, correct)
        for cursor in range(start, end):
            column, slot = x.locate(j, cursor)
            if T.i64(k) == column:
                right = _rounded(x.values[slot], compute, correction, correct)
                total, loss = _accumulate(left.to(acc), right.to(acc), total, loss, compensate)
    return total, loss


@kernel
def _span[F: T.fp](x: PackedRows[F], row: T.i64) -> tuple[T.i64, T.i64, bool]:
    """Trim trailing padding and check strict order before using a merge."""
    begin, end = x.span(row)
    previous = T.i64(-1)
    stop = begin
    ordered = True
    valid = True
    for cursor in range(begin, end):
        key, slot = x.locate(row, cursor)
        ordered = ordered and key > previous
        previous = key
        if x.values[slot].to(T.f32) != 0.0:
            stop = T.i64(cursor + 1)
            valid = ordered
    return begin, stop, valid


@kernel
def _checked_intersection[F: T.fp, C: T.fp, R: T.fp, A: T.fp](
    x: PackedRows[F],
    i: T.i64,
    j: T.i64,
    compute: type[C],
    correction: type[R],
    correct: bool,
    acc: type[A],
    compensate: bool,
) -> tuple[A, A, bool]:
    left, end, first = _span(x, i)
    right, stop, second = _span(x, j)
    total, loss = acc(0), acc(0)
    if first and second:
        for _ in range((end - left) + (stop - right)):
            if left < end and right < stop:
                p, a = x.locate(i, left)
                q, b = x.locate(j, right)
                if p == q:
                    u = _rounded(x.values[a], compute, correction, correct)
                    v = _rounded(x.values[b], compute, correction, correct)
                    total, loss = _accumulate(u.to(acc), v.to(acc), total, loss, compensate)
                if p <= q:
                    left += 1
                if q <= p:
                    right += 1
    else:
        total, loss = _unordered(x, i, j, compute, correction, correct, acc, compensate)
    return total, loss, first and second


@kernel
def _intersection[F: T.fp, C: T.fp, R: T.fp, A: T.fp](
    x: PackedRows[F],
    i: T.i64,
    j: T.i64,
    compute: type[C],
    correction: type[R],
    correct: bool,
    acc: type[A],
    compensate=False,
) -> tuple[A, A]:
    total, loss, _ = _checked_intersection(x, i, j, compute, correction, correct, acc, compensate)
    return total, loss


@kernel
def _intervals[F: T.fp, C: T.fp, R: T.fp, A: T.fp](
    x: PackedRows[F], i: T.i64, j: T.i64, compute: type[C], correction: type[R], correct: bool, acc: type[A]
) -> tuple[A, A]:
    """Zip equal-length aligned runs. Validate both rows before accepting the partial sum."""
    left, end = x.span(i)
    right, stop = x.span(j)
    length = end - left
    valid = length == stop - right and length % 16 == 0
    total = acc(0)
    if valid:
        last = T.i64(-1)
        for base in range(0, length, 16):
            p, _a = x.locate(i, left + base)
            q, _b = x.locate(j, right + base)
            valid = valid and min(p, q) > last and p % 16 == 0 and q % 16 == 0
            last = max(p, q) + 15
            for offset in range(16):
                col, a = x.locate(i, left + base + offset)
                key, b = x.locate(j, right + base + offset)
                valid = valid and col == p + offset and key == q + offset
                if p == q:
                    u = _rounded(x.values[a], compute, correction, correct)
                    v = _rounded(x.values[b], compute, correction, correct)
                    total = math.fma(u.to(acc), v.to(acc), total)
    if not valid:
        total, _ = _intersection(x, i, j, compute, correction, correct, acc)
    return total, acc(0)


@kernel
def _stage_run[F: T.fp](
    x: PackedRows[F], values: Vector[T.f32], keys: Vector[T.u32], row: T.i64, begin: T.i64, exact: bool, band: int
) -> None:
    """Each half warp certifies consecutive keys and publishes a one-based interval ID."""
    tid = block.thread_rank()
    lane, local = tid % 16, tid // 16
    key = T.u32(0)
    value = T.f32(0)
    if exact:
        col, slot = x.locate(row, begin + band * 16 + T.i64(lane))
        key = T.u32(col)
        value = x.values[slot].to(T.f32)
    source = tid % 32 // 16 * 16
    start = warp.shfl(key, source)
    good = exact and start % 16 == 0 and key == start + lane
    votes = T.u32(warp.ballot(good))
    if lane == 0:
        keys[local] = start // 16 + 1 if (votes >> source) & 65535 == 65535 else T.u32(0)
    values[local * 17 + lane] = value


@kernel
def _gram_tiles[F: T.fp](
    x: PackedRows[F],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    height: int,
    c: Matrix[T.f32] | None,
    alpha: T.f32,
    beta: T.f32,
    shift: T.f32,
    upper: bool,
    add: bool,
    update: bool,
    marks=0,
    observe=False,
) -> None:
    """Reuse verified packed rows across all sixteen columns of a triangular tile."""
    static_assert(runs >= 1 and runs <= 4 and tiles > 0, "one to four intervals per tile row")
    p, q = _triangle(T.i64(block.index().x), tiles)
    tid = block.thread_rank()
    a, b = tid // 16, tid % 16
    i = p * 16 + T.i64(a)
    j = q * 16 + T.i64(b)
    last = T.i64(x.rows) - 1
    left = [shared_array(T.f32, height * 17) for _ in range(runs)]
    right = left if tiles == 1 else [shared_array(T.f32, height * 17) for _ in range(runs)]
    first = [shared_array(T.u32, height) for _ in range(runs)]
    second = first if tiles == 1 else [shared_array(T.u32, height) for _ in range(runs)]
    lrow, rrow = min(i, last), min(q * 16 + T.i64(a), last)
    lstart, lend = x.span(lrow)
    rstart, rend = x.span(rrow)
    for band in [t for t in range(runs)]:
        _stage_run(x, left[band], first[band], lrow, lstart, lend - lstart == runs * 16, band)
        if tiles > 1:
            _stage_run(x, right[band], second[band], rrow, rstart, rend - rstart == runs * 16, band)
    block.sync()
    live = j <= i and i <= last
    valid = True
    ordered = False
    hits = T.u32(0)
    if live:
        total = T.f32(0)
        prior = T.u32(0)
        for band in [t for t in range(runs)]:
            u, v = first[band][a], second[band][b]
            valid = valid and min(u, v) > prior
            prior = max(u, v)
            if u == v:
                if observe:
                    hits |= T.u32(1 << band)
                for k in [t for t in range(16)]:
                    total = math.fma(left[band][a * 17 + k], right[band][b * 17 + k], total)
        if not valid:
            total, _, ordered = _checked_intersection(x, i, j, T.f32, T.f32, False, T.f32, False)
        if update:
            store_symmetric(c, out, i, j, alpha * total, beta, shift, upper, add)
        else:
            out[i, j] = total
            if i != j:
                out[j, i] = total
    if observe:
        mark_lanes(marks, valid)
        mark_lanes(marks, live, 1, valid)
        for band in [t for t in range(runs)]:
            mark_lanes(marks, (hits >> band) & 1 != 0, 2 + band, valid)
        mark_lanes(marks, ordered, 2 + runs, not valid)


@kernel
def _triangular[F: T.fp](x: PackedRows[F], out: Matrix[T.f32], dot: Kernel[..., tuple[T.fp, T.fp]]) -> None:
    for i, j in items(out):
        if i >= j:
            value, _ = dot(x, i, j, T.f32, T.f32, False, T.f32)
            out[i, j] = value
            if i != j:
                out[j, i] = value


@kernel
def _update[F: T.fp, A: T.fp, B: T.fp](
    x: PackedRows[F] | Matrix[F],
    c: Matrix[T.f32] | None,
    out: Matrix[T.f32],
    dot: Kernel[..., tuple[T.fp, T.fp]],
    alpha: T.f32,
    beta: T.f32,
    shift: T.f32,
    compute: type[A],
    correction: type[B],
    correct=False,
    upper=False,
    add=False,
) -> None:
    for i, j in items(out):
        if i >= j:
            result = T.f32(0)
            if alpha != 0.0:
                value, _ = dot(x, i, j, compute, correction, correct, T.f32)
                result = alpha * value
            store_symmetric(c, out, i, j, result, beta, shift, upper, add)


@kernel
def _verify[F: T.fp, A: T.fp](
    x: PackedRows[F] | Matrix[F],
    c: Matrix[T.f32] | None,
    result: Matrix[T.f32],
    errors: Matrix[A],
    dot: Kernel[..., tuple[T.fp, T.fp]],
    alpha: T.f32,
    beta: T.f32,
    shift: T.f32,
    limit: A,
    refine: bool,
    upper: bool,
    add: bool,
    compensate: bool,
    tiles: int,
) -> None:
    """Check both entries of a pair against the original inputs, before and after any repair."""
    tile = T.i64(block.index().x)
    p, q = _triangle(tile, tiles)
    group = cg.this_thread_block()
    rank = T.i64(group.thread_rank())
    i, j = p * 16 + rank // 16, q * 16 + rank % 16
    before = T.f32(0).to(errors.dtype)
    delta = T.f32(0).to(errors.dtype)
    if j <= i and i < result.shape[0]:
        expected = T.f32(0).to(errors.dtype)
        loss = T.f32(0).to(errors.dtype)
        if alpha != 0.0:
            value, tail = dot(x, i, j, T.f32, T.f32, False, errors.dtype, compensate)
            expected = alpha.to(errors.dtype) * value
            if compensate:
                loss = math.fma(alpha.to(errors.dtype), value, -expected) + alpha.to(errors.dtype) * tail
        if add and c is not None:
            old = c[j, i] if upper else c[i, j]
            expected, loss = _accumulate(beta.to(errors.dtype), old.to(errors.dtype), expected, loss, compensate)
        if i == j:
            expected, loss = _accumulate(shift.to(errors.dtype), T.f32(1).to(errors.dtype), expected, loss, compensate)
        if compensate:
            expected, loss = _two_sum(expected, loss)
        left = math.abs((result[i, j].to(errors.dtype) - expected) - loss)
        right = math.abs((result[j, i].to(errors.dtype) - expected) - loss)
        delta = max(left, right) if math.isfinite(left) and math.isfinite(right) else T.f32(math.inf).to(errors.dtype)
        before = delta
        if refine and delta > limit and math.isfinite(delta):
            rounded = expected.to(T.f32)
            result[i, j] = rounded
            if i != j:
                result[j, i] = rounded
            delta = math.abs((rounded.to(errors.dtype) - expected) - loss)
    block_errors(errors, tile, before, delta, refine)


@kernel
def _finish(
    gram: Matrix[T.f32],
    cross: Matrix[T.f32] | None,
    c: Matrix[T.f32] | None,
    alpha: T.f32,
    beta: T.f32,
    shift: T.f32,
    mixed: bool,
    upper: bool,
    add: bool,
    tiles: int,
) -> None:
    """Read the initialized lower triangle and transpose each tile through shared memory."""
    p, q = _triangle(T.i64(block.index().x), tiles)
    rank = T.i64(block.thread_rank())
    r, s = rank // 16, rank % 16
    i, j = p * 16 + r, q * 16 + s
    mirror = shared_array(T.f32, 16 * 17)
    if i >= j and i < gram.shape[0]:
        value = gram[i, j]
        if mixed and cross is not None:
            value = cross[i, j] + cross[j, i] - value
        value = symmetric_value(c, i, j, alpha * value, beta, shift, upper=upper, add=add)
        gram[i, j] = value
        mirror[r * 17 + s] = value
    block.sync()
    row, col = q * 16 + r, p * 16 + s
    if row < col and col < gram.shape[0]:
        gram[row, col] = mirror[s * 17 + r]


_EXCHANGED: Mapping[str, tuple[type[T.FloatingPoint], ...]] = {
    "sm_120a": (T.f32,),
    "sm_90a": (T.f32, T.f16, T.bf16),
}
_FINISH_LAYOUT = (("finish_tile", 16), ("finish_stride", 17), ("mirror_store", "shared transpose"))
_ENTRY_CHECKS = tuple(("writes_entry", *(f"matches_{band}" for band in range(runs))) for runs in range(5))


def _tile_checks(runs: int, region: int, staged: bool, paired: bool) -> tuple[str, ...]:
    """A staged product can pair different interval positions."""
    checks = ("diagonal_correction", "specialized_mirror")
    if region:
        checks += ("writes_tile",)
    sides = ("left", "right") if staged else ("matches",)
    checks += tuple(f"{side}_{band}" for side in sides for band in range(runs))
    if paired and runs > 16:
        checks += ("aligned_slots",)
    return checks


def syrk(
    x: Input | ScaledRows,
    c: Tensor | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    diagonal_shift: float = 0.0,
    storage: type[T.FloatingPoint] | type[Scaled] | None = None,
    compute: type[T.FloatingPoint] | None = None,
    accumulation: type[T.FloatingPoint] = T.f32,
    correction: type[T.FloatingPoint] | Residuals | None = None,
    target_error: float | None = None,
    engine: Literal["native", "integer"] = "native",
    scaling: Literal["floor", "cover"] | None = None,
    symmetry: Literal["lower", "upper"] = "lower",
) -> Tensor:
    """Return alpha X Xᵀ + beta C + diagonal_shift I, mirroring the chosen triangle of C.

    Integer MX products skip disjoint sparse groups. A target checks absolute error on
    the original inputs and synchronizes. Explicit precision choices are strict.
    """
    if isinstance(x, ScaledRows):
        if target_error is not None:
            raise ValueError("target_error requires the original rows before packing")
        if storage is not None or compute is not None or correction is not None or accumulation is not T.f32:
            raise TypeError("packed rows fix storage, compute and accumulation")
        if engine != "native" or scaling is not None:
            raise ValueError("choose scaling when packing native rows")
        _check_update(x.rows, c, beta, symmetry)
        return gram(x.values, x.scales, x.rows, x.columns, x.cover, c, alpha, beta, diagonal_shift, symmetry)
    if scaling is None:
        scaling = "floor"
    if engine not in ("native", "integer") or scaling not in ("floor", "cover"):
        raise ValueError("choose native or integer engine and floor or cover scaling")
    if engine == "integer" and storage not in (MXFP4, MXFP8):
        raise ValueError("integer products require MXFP4 or MXFP8 storage")
    if scaling == "cover" and storage not in (MXFP4, MXFP8, NVFP4):
        raise ValueError("cover scaling requires block-scaled storage")
    if engine == "integer" and (
        compute is not None or (correction is not None and not isinstance(correction, Residuals))
    ):
        raise ValueError("integer correction requires MX residuals without a compute override")
    if (
        isinstance(x, PackedRows)
        and c is None
        and alpha == 1
        and beta == 0
        and diagonal_shift == 0
        and storage is None
        and compute is None
        and accumulation is T.f32
        and correction is None
        and symmetry == "lower"
    ):
        if target_error is None:
            return _plain(x)
        return _execute(x, None, 1.0, 0.0, 0.0, None, None, T.f32, None, target_error, symmetry, direct=True)
    execute = _repeat if isinstance(x, PackedRows) and target_error is None else _execute
    return execute(
        x,
        c,
        alpha,
        beta,
        diagonal_shift,
        storage,
        compute,
        accumulation,
        correction,
        target_error,
        symmetry,
        engine,
        scaling,
    )


def _check_update(n: int, c: Tensor | None, beta: float, symmetry: str) -> None:
    if symmetry not in ("lower", "upper"):
        raise ValueError("symmetry must be lower or upper")
    if c is None and beta != 0:
        raise ValueError("nonzero beta requires c")
    if c is not None and (c.shape != (n, n) or c.dtype not in _FLOATS):
        raise ValueError(f"expected a floating c of shape {(n, n)}")


@held
def _plain(x: PackedRows) -> Tensor:
    return _execute(x, None, 1.0, 0.0, 0.0, None, None, T.f32, None, None, "lower", direct=True)


def _floor_limit(limit: float) -> float:
    """Round the limit down so the device never accepts a larger FP32 error."""
    rounded = np.float32(min(limit, float(np.finfo(np.float32).max)))
    if float(rounded) > limit:
        rounded = np.nextafter(rounded, np.float32(0))
    return float(rounded)


def _tile_parameters(
    grid: Blocks | None,
    validation: Blocks | None,
    width: int,
    native: bool,
    reuse: bool,
    scratch: int,
    vote_bytes: int,
    inline: bool,
    paired: bool,
    unroll: bool,
    interleaved: bool,
    block_side: int,
    region: int,
) -> tuple[tuple[str, str | int], ...]:
    """Describe both grids from the actual launch objects."""
    if grid is None:
        return ()
    runs = width // 16
    common = (
        *grid.parameters(),
        ("tile_side", 16),
        ("intervals", runs),
        ("mapping", "folded lower triangle"),
        ("tail", "clamp loads and mask stores"),
        ("fallback", _intersection.name),
    )
    if region:
        return (
            *common,
            ("shared_bytes", 0),
            ("workspace_bytes", 0),
            ("panel_layout", "contiguous rows"),
            ("block_tile_side", 16 * region),
            ("warps_per_axis", region),
            ("validation", "inline block vote"),
            ("validation.lanes_per_row", region),
            ("validation.key_lanes_per_row", region if native else width),
            ("validation.key_order", "strided" if native else "contiguous"),
            ("key_check", "row boundaries, every column and band separation"),
            ("product", "warp matrix" if native else "FP32 FMA"),
        )
    if inline:
        return (
            *common,
            ("shared_bytes", 0),
            ("workspace_bytes", 0),
            ("panel_layout", "blocked BSR" if block_side else "interleaved ELL"),
            ("block_side", block_side),
            (
                "key_check",
                "check row offsets, blocks and band separation"
                if block_side
                else "half warp per group, check every key and band separation",
            ),
            ("validation", "inline warp vote"),
            ("product", "warp matrix" if native else "FP32 FMA"),
        )
    if validation is None:
        assert grid.threads is not None
        height = grid.threads // 16
        copies = 1 if grid.x == 1 else 2
        return (
            *common,
            ("staged_rows", height),
            ("staged_copies", copies),
            ("shared_bytes", runs * height * copies * 18 * 4),
            ("shared_stride", 17),
            ("barriers_per_block", 1),
            ("guard_scope", "entry"),
            ("merge_when", "both rows strictly ordered after trimming zero padding"),
            ("unordered_fallback", _unordered.name),
            ("key_check", "half warp verifies length, alignment and every key"),
        )
    return (
        *common,
        ("shared_bytes", 0),
        ("key_check", "shared aligned runs, strictly increasing within each tile"),
        (
            "panel_match",
            "unrolled peer shuffle"
            if unroll
            else "ordered mask walk"
            if paired
            else "warp ballot by column, first matching lane",
        ),
        ("panel_lanes", min(16, runs) if paired else runs),
        ("validation.kernel", check_pairs.name if paired else check_tiles.name),
        ("validation.scope", "one run" if paired else "one row group"),
        ("validation.order", "row first" if not paired or interleaved else "pair first"),
        ("panel_keys", "positive, zero rejects run" if paired else "group flag then raw IDs"),
        ("panel_broadcast", "ballot or match_any" if paired and runs > 16 else "match_any" if paired else "load"),
        *(
            (("panel_word_bits", 64), ("panel_words_per_row_run", 8), ("panel_order", "ascending K, low then high"))
            if paired
            else ()
        ),
        *((f"validation.{key}", value) for key, value in validation.parameters()),
        ("validation.shared_bytes", vote_bytes),
        ("panel_layout", "16x16 FP32 pair tiles" if paired else "row major" if native else "column major"),
        ("workspace_bytes", scratch),
        (
            "workspace_replay",
            "private when idle" if reuse else "fresh",
        ),
        ("workspace_limit", SPARE_BYTES),
    )


def _execute(
    x: Input,
    c: Tensor | None,
    alpha: float,
    beta: float,
    diagonal_shift: float,
    storage: type[T.FloatingPoint] | type[Scaled] | None,
    compute: type[T.FloatingPoint] | None,
    accumulation: type[T.FloatingPoint],
    correction: type[T.FloatingPoint] | Residuals | None,
    target_error: float | None,
    symmetry: str,
    engine: str = "native",
    scaling: str = "floor",
    *,
    direct: bool = False,
) -> Tensor:
    describe = tracing.active() or active.get() is not None
    start = perf_counter_ns() if describe else 0
    values = x if isinstance(x, Tensor) else x.values
    device = call_device(values, c)
    if isinstance(x, Tensor) and len(x.shape) != 2:
        raise ValueError("syrk requires a matrix")
    n, k = x.shape if isinstance(x, Tensor) else (int(x.rows), int(x.columns))
    _check_update(n, c, beta, symmetry)
    if target_error is not None and (not isfinite(target_error) or target_error < 0):
        raise ValueError("target_error must be finite and nonnegative")
    if values.dtype not in _FLOATS or accumulation is not T.f32:
        raise TypeError("syrk requires FP8, FP16, BF16 or FP32 input and FP32 accumulation")
    fmt = storage() if storage in (MXFP4, MXFP8, NVFP4) else None
    algorithm = "dense rows" if isinstance(x, Tensor) else "row intersection"
    instruction = "f32 fma"
    tile_side = 64
    warp_words = False
    expansion = None
    residual_plan: list[tuple[str, str | int]] = []
    if isinstance(correction, Residuals):
        expansion, correction = correction, None
        tail = expansion.format()
        if fmt is None or fmt.scale != tail.scale or fmt.block != tail.block:
            raise ValueError("residuals and block-scaled storage must share the scale format and block width")
        if compute is not None and compute is not (T.f8e4m3fn if isinstance(tail, MXFP8) else T.f4e2m1):
            raise ValueError("compute must match the residual code type")
        compute = None
    mixed = isinstance(fmt, MXFP4) and correction is T.f8e4m3fn and compute in (None, T.f8e4m3fn)
    cross_instruction = ""
    integer = engine == "integer"
    cover = scaling == "cover"
    four = isinstance(fmt, MXFP4)
    tail_four = expansion.format is MXFP4 if expansion else four
    if integer:
        if k == 0 or n == 0:
            raise ValueError("integer MX products require positive dimensions")
        algorithm = "packed integer gram"
        instruction = "signed doubled E2M1" if four else "signed E4M3 significands and shifts"
        if four != tail_four:
            instruction = "integer E2M1 and E4M3 significands and shifts"
    elif fmt is not None:
        if k == 0 or (isinstance(x, Tensor) and (x.dtype is not T.f32 or k % 64)):
            raise ValueError("block scaling needs positive K and dense inputs require FP32 with K divisible by 64")
        if not mixed and (compute is not None or correction is not None):
            raise ValueError("only MXFP4 with E4M3 correction supports a mixed block-scaled product")
        code = Dtype.F8E4M3FN if isinstance(fmt, MXFP8) else Dtype.F4E2M1
        form = device.target.matrix_scaled(code, code, fmt.scale, fmt.block[1])
        if form is None:
            raise TargetError(
                f"{fmt.name} syrk",
                device.target.arch,
                "no matching block-scaled matrix instruction",
                "omit storage or use hardware with native block scaling",
            )
        algorithm, instruction = "block-scaled gram", form.text
        warp_words = (
            isinstance(device.target, NV)
            and not form.tensor_memory
            and form.code_bits == fmt.elem.bits
            and form.depth == 256 // form.code_bits
        )
        if expansion is not None:
            algorithm = "block residual expansion"
            if isinstance(device.target, NV) and not form.tensor_memory:
                small = Constraint("small_tile_rows", n, maximum=256)
                tile_side = 16 if small.passed else 32
                residual_plan.extend(small.parameters())
            residual_plan.append(("matrix_unit", "tensor memory" if form.tensor_memory else "warp"))
            other = Dtype.F8E4M3FN if expansion.format is MXFP8 else Dtype.F4E2M1
            pairs = [("head_tail", code, other), ("tail_head", other, code)]
            if expansion.degree > 1:
                pairs.append(("tail_tail", other, other))
            for role, left, right in pairs:
                product = device.target.matrix_scaled(left, right, fmt.scale, fmt.block[1])
                if product is None:
                    raise TargetError(
                        "scaled residuals", device.target.arch, f"missing native {role} instruction", "omit correction"
                    )
                residual_plan.append((role + "_instruction", product.text))
            residual_plan.extend(
                (
                    ("residual_degree", expansion.degree),
                    ("residual_gain", 8 if isinstance(fmt, NVFP4) else 1),
                    ("residual_planes", expansion.plane_count),
                    ("products_per_panel", expansion.products),
                    ("product_order", "descending total degree"),
                )
            )
        if mixed:
            cross = device.target.matrix_scaled(code, Dtype.F8E4M3FN, fmt.scale, fmt.block[1])
            if cross is None:
                raise TargetError(
                    "MXFP4 x MXFP8",
                    device.target.arch,
                    "no mixed block-scaled instruction",
                    "omit compute and correction",
                )
            algorithm, cross_instruction = "symmetric cross correction", cross.text
    elif storage is not None and storage is not values.dtype:
        raise TypeError("plain storage must match X.dtype")
    if any(dtype is not None and dtype not in _FLOATS for dtype in (compute, correction)):
        raise TypeError("compute and correction require FP8, FP16, BF16 or FP32")
    precision = compute or T.f32
    width = longest_row(x) if isinstance(x, PackedRows) else 0
    interval = fmt is None and width >= 16 and width % 16 == 0
    tiles = (n + 15) // 16
    groups = tiles * (tiles + 1) // 2
    target = device.target
    metal = isinstance(target, Apple)
    packed_product = direct or (
        isinstance(x, PackedRows) and alpha != 0 and fmt is None and precision is T.f32 and correction is None
    )
    min_rows = 1 if metal else 16
    if target.rules("syrk") == "gfx1201":
        min_rows = 512 if isinstance(x, Bsr) and int(x.block) == 8 else 1000
    checks = (
        (
            Constraint("packed_f32_product", int(packed_product), minimum=1),
            Constraint("rows", n, minimum=min_rows),
            Constraint("longest_row", width, minimum=16),
            Constraint("interval_remainder", width % 16, maximum=0),
            Constraint("triangle_blocks", groups, maximum=0x7FFFFFFF),
        )
        if describe or packed_product
        else ()
    )
    tile_candidate = packed_product and all(check.passed for check in checks)
    reference = T.f64 if target_error is not None and target.has(Feature.FLOAT64) else T.f32
    compensate = target_error is not None
    refine = target_error is not None and storage is None and compute is None and correction is None
    dtype = values.dtype
    kind = Dtype.F16 if dtype is T.f16 else Dtype.BF16
    native = (
        bool(checks) and dtype in (T.f16, T.bf16) and isinstance(target, NV) and target.matrix_depth(kind, kind) == 16
    )
    wide_panels = target.rules("syrk") in ("sm_86", "sm_89", "sm_120a")
    panel_limit = 64 if metal or dtype is not T.f32 else 1024 if wide_panels else 256
    panel_checks = (
        (
            Constraint("plain_packed_gram", int(direct), minimum=1),
            Constraint("panel_target", int(metal or isinstance(target, NV)), minimum=1),
            Constraint("panel_rows", n, minimum=128 if 256 < width <= panel_limit else 512),
            Constraint("panel_width", width, maximum=panel_limit),
            Constraint("common_rows", common_rows(x) if isinstance(x, PackedRows) else 0, minimum=8),
            Constraint(
                "panel_precision", int(native or dtype is T.f32 or (metal and dtype in (T.f16, T.bf16))), minimum=1
            ),
        )
        if describe or direct
        else ()
    )
    registers = direct and tile_candidate and all(c.passed for c in panel_checks)
    stage_rows = 2048 if dtype is T.f32 else 8192
    ell_checks = (
        (
            Constraint("ell_layout", int(isinstance(x, Ell)), minimum=1),
            Constraint("ell_target", int(target.rules("syrk") in ("sm_86", "sm_120a")), minimum=1),
            Constraint("ell_precision", int(native or dtype is T.f32), minimum=1),
            Constraint("ell_width", width, maximum=32),
            Constraint("ell_rows", n, maximum=stage_rows - 1),
            Constraint("ell_slots", n * width, maximum=0xFFFFFFFF),
        )
        if describe or registers
        else ()
    )
    block_side = int(x.block) if isinstance(x, Bsr) else 0
    bsr_checks = (
        (
            Constraint("bsr_side", int(block_side in (2, 4, 8, 16)), minimum=1),
            Constraint("bsr_target", int(target.rules("syrk") in ("sm_86", "sm_120a")), minimum=1),
            Constraint("bsr_width", width, maximum=32),
            Constraint("bsr_rows", n, maximum=2047),
        )
        if describe or registers
        else ()
    )
    blocked = registers and all(c.passed for c in bsr_checks)
    row_checks = (
        (
            Constraint("contiguous_rows", int(isinstance(x, Csr | OrderedCoo)), minimum=1),
            Constraint(
                "row_target",
                int(target.rules("syrk") == "sm_86" or (target.rules("syrk") == "sm_120a" and native)),
                minimum=1,
            ),
            Constraint("row_width", width, maximum=32),
            Constraint("row_slots", values.shape[0], minimum=n * width, maximum=n * width),
            Constraint("region_rows", n, maximum=2047),
        )
        if describe or registers
        else ()
    )
    region = (4 if native else 2) if registers and all(c.passed for c in row_checks) else 0
    inline = region != 0 or blocked or (registers and all(c.passed for c in ell_checks))
    compact = inline and isinstance(x, Ell) and target.rules("syrk") == "sm_120a" and dtype is T.f32
    panels = registers and not inline
    fold_checks = (
        (
            Constraint("fold_target", int(target.rules("syrk") == "sm_86"), minimum=1),
            Constraint("fold_native", int(native), minimum=1),
            Constraint("fold_rows", n, minimum=8192),
            Constraint("fold_width", width, maximum=32),
        )
        if panels
        else ()
    )
    grouped = panels and all(c.passed for c in fold_checks)
    exchange_checks = (
        (
            Constraint("exchange_target", int(bool(target.measured("syrk", _EXCHANGED))), minimum=1),
            Constraint(
                "exchange_precision",
                int((native or dtype is T.f32) and dtype in (target.measured("syrk", _EXCHANGED) or ())),
                minimum=1,
            ),
            Constraint("exchange_rows", n, minimum=8192),
            Constraint("exchange_width", width, maximum=32),
        )
        if describe or panels
        else ()
    )
    exchange = panels and all(c.passed for c in exchange_checks)
    shared_checks = (
        (
            Constraint(
                "tile_target", int(isinstance(target, (NV, Apple)) or target.rules("syrk") == "gfx1201"), minimum=1
            ),
            Constraint("tile_warp", target.warp_size, minimum=32, maximum=32),
            Constraint("shared_width", width, maximum=64),
        )
        if checks
        else ()
    )
    tiled = tile_candidate and (registers or all(c.passed for c in shared_checks))
    regions = ceildiv(tiles, region) if region else 0
    height = min(16, 4 * ceildiv(n, 4))
    if region:
        grid = Blocks(regions * (regions + 1) // 2, threads=32 * region**2)
    else:
        grid = Blocks(groups, threads=32 if registers else height * 16) if tiled else None
    pair_checks = (
        (
            Constraint("pair_target", int(isinstance(target, NV)), minimum=1),
            Constraint("pair_precision", int(dtype is T.f32), minimum=1),
            Constraint("pair_width", width, minimum=128),
        )
        if describe or panels
        else ()
    )
    paired = panels and all(c.passed for c in pair_checks)
    unroll = paired and target.rules("syrk") == "sm_120a" and width <= 256
    interleaved = isinstance(x, Ell)
    validation = Blocks(tiles, width // 16, threads=128) if paired else Blocks(tiles, threads=256) if panels else None
    vote_bytes = validation.threads // target.warp_size * 4 if metal and validation and validation.threads else 0
    scaled = fmt is not None and alpha != 0
    packed_words = False
    panel_step = 1
    pack_rows = n
    word_checks: tuple[Constraint, ...] = ()
    chunk = 1
    masked = False
    group = 1
    striped = False
    if scaled and not integer and fmt:
        depth = (k + 63) // 64
        terms = expansion.plane_count if expansion else 2 if mixed else 1
        required = depth * n * (64 + 64 // fmt.block[1]) * terms + (4 * n * n if mixed else 0)
        warp_sparse = (
            expansion is not None and tile_side <= 32 and not isinstance(fmt, NVFP4) and isinstance(x, PackedRows)
        )
        if warp_sparse:
            short = depth < 4
            checks_mx = (
                Constraint("mask_panels", depth, minimum=2 if short else 4, maximum=3 if short else 32),
                Constraint("mask_common_rows", common_rows(x), minimum=8),
            )
            if short:
                estimate = int(x.disjoint_percent) if isinstance(x, Bsr | Csr | Ell | OrderedCoo) else UNKNOWN_PERCENT
                checks_mx += (
                    Constraint("mask_short_target", int(target.rules("syrk") == "sm_120a"), minimum=1),
                    Constraint("mask_short_rows", n, minimum=SUPPORT_ROWS),
                    Constraint("disjoint_percent", estimate, minimum=60, maximum=100),
                )
            masked = all(check.passed for check in checks_mx)
            residual_plan.extend(item for check in checks_mx for item in check.parameters())
            if masked:
                tile_side = 16
                required += depth * n * 4
        limits = device.adapter.limits.max_grid
        ceiling = limits[1] if limits else 0x7FFFFFFF
        bits = fmt.elem.bits
        prefix = f"fp{bits}"
        padded_rows = (n + 63) // 64 * 64
        word_bytes = depth * padded_rows * (bits * 8 + 64 // fmt.block[1])
        word_checks = (
            Constraint(f"{prefix}_warp", int(warp_words), minimum=1),
            Constraint(f"{prefix}_planes", terms, maximum=1),
            Constraint(f"{prefix}_grid_rows", padded_rows, maximum=limits[0] if limits else 0x7FFFFFFF),
            Constraint(f"{prefix}_panel_count", depth, maximum=ceiling),
            Constraint(
                f"{prefix}_packed_bytes",
                word_bytes,
                maximum=min(SPARE_BYTES, required * (bits // 4)),
            ),
        )
        packed_words = all(check.passed for check in word_checks)
        residual_plan.extend(item for check in word_checks for item in check.parameters())
        if packed_words:
            tiles64 = padded_rows // 64
            count = PANELS[type(fmt)].count(depth)
            panel_step = panel_group(device, fmt, tiles64 * (tiles64 + 1) // 2, count, "gram", residual_plan)
            pack_rows = padded_rows
            required = word_bytes
            residual_plan.extend(
                (
                    *word_parameters(fmt, depth),
                    ("fragment_source", "packed registers"),
                    ("warp_tile_rows", 32),
                    ("warp_tile_columns", 32),
                    ("matrix_unit", "warp"),
                    ("padding", depth * 64 - k),
                    ("row_padding", pack_rows - n),
                    ("tail", "zero rows and masked stores" if n != pack_rows else "none"),
                )
            )
        if required <= SPARE_BYTES and depth <= ceiling:
            chunk = depth
        residual_plan.extend(
            (("full_panel_bytes", required), ("pack_grid_y_limit", ceiling), ("panels_per_launch", chunk))
        )
        if warp_sparse or (isinstance(x, PackedRows) and expansion is None):
            group, striped = packing_group(device, chunk, packed_words, residual_plan)
    packing = Blocks(pack_rows, ceildiv(chunk, group), threads=32 * group) if scaled and not integer else None
    panel_k = 64 * chunk if packing else k
    side = (n + tile_side - 1) // tile_side
    gram_threads = 128 if packed_words else 64 if tile_side == 16 else None
    gram_grid = Blocks(side * (side + 1) // 2, threads=gram_threads) if scaled and not integer else None
    cross_grid = Blocks(side * side) if scaled and mixed else None
    scratch = 0
    mx_groups = (k + 31) // 32
    mask_bytes = 4 * n * mx_groups if integer and scaled and not isinstance(x, Tensor) else 0
    degree = expansion.degree if expansion else 0
    planes = expansion.plane_count if expansion else 1
    if scaled and integer:
        if expansion:
            residual_plan.extend(
                (
                    ("residual_degree", degree),
                    ("residual_planes", expansion.plane_count),
                    ("products_per_panel", expansion.products),
                    ("product_order", "descending total degree"),
                )
            )
        panel_k = mx_groups * 32
        scratch = n * mx_groups * ((17 if four else 33) + (planes - 1) * (17 if tail_four else 33)) + mask_bytes
    elif scaled and fmt is not None:
        size = pack_rows * panel_k
        if masked:
            mask_bytes = n * chunk * 4
        terms = expansion.plane_count if expansion else 2 if mixed else 1
        code_bytes = size // 2 if packed_words and not isinstance(fmt, MXFP8) else size
        scratch = (code_bytes + size // fmt.block[1]) * terms + (4 * n * n if mixed else 0) + mask_bytes
    if panels:
        staged = 16 * width * (4 if dtype is T.f32 else 2)
        scratch = tiles * ((width // 16 + int(not paired)) * 4 + staged)
    reuse = (
        (panels or packing is not None or (scaled and integer))
        and c is None
        and target_error is None
        and scratch <= SPARE_BYTES
    )
    if registers:
        if inline:
            algorithm = "inline row panels" if region else "inline BSR panels" if blocked else "inline ELL panels"
        else:
            algorithm = "paired register panels" if paired else "checked register panels"
        if native and isinstance(target, NV):
            precision = dtype
            instruction = target.matrix_instruction(kind, kind) or instruction
    elif tiled:
        algorithm = "tiled row intersection"
    body = gram_panels.name if panels else _gram_tiles.name if tiled else _triangular.name if direct else _update.name
    if inline:
        body = gram_rows.name if region else gram_bsr.name if blocked else gram_ell.name
    if scaled:
        body = integer_gram.name if integer else packed_gram.name if packed_words else _finish.name
    elif alpha == 0:
        algorithm, instruction, cross_instruction = "addend only", "none", ""
    verify_grid = Blocks(groups, threads=256) if target_error is not None and n else None
    errors = BlockErrors(device, groups, reference, refine=refine) if target_error is not None else None
    reference_name = "compensated f32" if reference is T.f32 else "compensated f64"
    out = device._empty(T.f32, n, n)
    source = x.by_row() if isinstance(x, Coo) else x
    dot = _dense if isinstance(source, Tensor) else _intervals if interval else _intersection
    upper = symmetry == "upper"
    update = (
        source,
        c,
        out,
        dot,
        alpha,
        beta,
        diagonal_shift,
        precision,
        correction or T.f32,
        correction is not None,
        upper,
        beta != 0,
    )
    plain_gram = alpha == 1 and beta == 0 and diagonal_shift == 0
    launches: list[Launch] = []
    if scaled and integer:
        launches = integer_stages(
            source,
            out,
            mx_groups,
            four,
            tail_four,
            cover,
            reuse,
            degree,
            planes,
            c,
            alpha,
            beta,
            diagonal_shift,
            upper,
        )
    elif gram_grid is not None and fmt is not None and packing is not None:
        packed_update = (plain_gram, c, alpha, beta, diagonal_shift, upper, beta != 0) if packed_words else None
        launches, cross_output = scaled_gram(
            source,
            fmt,
            gram_output(out, fmt, panel_step, plain_gram, residual_plan) if packed_words else out,
            gram_grid,
            cross_grid,
            packing,
            panel_k,
            reuse,
            expansion,
            tile_side,
            cover,
            masked,
            packed_update,
            panel_step,
        )
        if not packed_words:
            finish = (out, cross_output, c, alpha, beta, diagonal_shift, mixed, upper, beta != 0, tiles)
            launches.append(Launch("", _finish, finish, Blocks(groups, threads=256)))
    verification = None
    if errors is not None and errors.partials is not None and verify_grid is not None and target_error is not None:
        verification = Launch(
            "verify.",
            _verify,
            (
                source,
                c,
                out,
                errors.partials,
                _dense if isinstance(source, Tensor) else _intersection,
                alpha,
                beta,
                diagonal_shift,
                _floor_limit(target_error) if reference is T.f32 else float(target_error),
                refine,
                upper,
                beta != 0,
                compensate,
                tiles,
            ),
            verify_grid,
        )
    scope = nullcontext()
    if describe:
        missed = ", ".join(check.name for check in (*checks, *shared_checks) if not check.passed)
        skipped = ", ".join(c.name for c in (*checks, *panel_checks) if not c.passed)
        pair_skipped = ", ".join(c.name for c in (*checks, *panel_checks, *pair_checks) if not c.passed)
        row_skipped = ", ".join(c.name for c in (*checks, *panel_checks, *row_checks) if not c.passed)
        bsr_skipped = ", ".join(c.name for c in (*checks, *panel_checks, *bsr_checks) if not c.passed)
        ell_skipped = ", ".join(c.name for c in (*checks, *panel_checks, *ell_checks) if not c.passed)
        bodies = (check_pairs.name if paired else check_tiles.name, body) if panels else (body,)
        stages: list[tuple[str, str | int]] = []
        if registers and native:
            stages.extend(
                (
                    ("diagonal", "FP32 row sum of squares"),
                    ("diagonal_guard", "valid diagonal tile"),
                    ("diagonal_lanes_per_row", 1),
                    ("diagonal_group", 8),
                    ("diagonal_groups", width // 8),
                    ("diagonal_fallback", _intersection.name),
                    ("matrix_store", "strict lower and mirror"),
                )
            )
        if registers:
            stages.extend(
                (
                    ("mirror_store", "eight contiguous columns" if exchange else "direct"),
                    ("guard_scope", "tile"),
                    ("interval_masks", "left and right" if panels else "same slot"),
                    ("mirror_xor", 4 if exchange else 0),
                    ("mirror_guard", "valid full off-diagonal tile" if exchange or compact else "none"),
                )
            )
        if inline and interleaved:
            stages.extend(
                (
                    ("panel_values", "live ELL"),
                    ("value_offset_bits", 32 if native or compact else 64),
                    ("compact_target", "sm_120a"),
                    ("compact_precision", "f32"),
                )
            )
        if panels:
            stages.extend(item for check in fold_checks for item in check.parameters())
            stages.extend(
                (
                    ("panel_values", "staged"),
                    ("folded_row_group", FOLDED_ROWS if grouped else 1),
                    ("fold_order", "columns in full strips, row-major tail" if grouped else "row-major"),
                )
            )
        if paired:
            stages.extend(
                (("panel_unroll_target", "sm_120a"), ("panel_unroll_limit", 256), ("panel_unrolled", int(unroll)))
            )
            if width > 256:
                stages.extend(
                    (
                        ("panel_mask_bits", 64),
                        ("panel_slot_check", "block vote on strictly separated pairs of interval IDs"),
                        ("panel_slot_match", "equal positions"),
                        ("panel_slot_passes", ceildiv(width, 512)),
                        ("panel_slot_fallback", "cross-group match_any"),
                        ("panel_match_groups", ceildiv(width, 256) ** 2),
                    )
                )
        if tiled and not registers:
            stages.append(("fused_update", int(not direct)))
        if scaled and fmt is not None:
            sparse = isinstance(source, PackedRows)
            columns = 32 if integer else 64 * group
            accumulator = "f32"
            if integer:
                accumulator = "i32" if four else "i64"
                if four != tail_four and (degree > 1 or not four):
                    accumulator = "i32/i64"
            stages.extend(
                (
                    ("engine", engine),
                    ("scaling", "amax / 6" if isinstance(fmt, NVFP4) and not cover else scaling),
                    *packing_parameters(sparse, columns, group, striped, chunk, packing),
                    ("packing_arithmetic", "f32 input, integer bits" if integer else "f32"),
                    ("epilogue", "f32"),
                    ("residual_arithmetic", "f32" if expansion else "none"),
                    ("block_accumulator", accumulator),
                    ("code_bits", 8 if isinstance(fmt, MXFP8) else 4),
                    (
                        "buffer_bits_per_code",
                        4 if (packed_words and not isinstance(fmt, MXFP8)) or (integer and four) else 8,
                    ),
                )
            )
            if cover and isinstance(fmt, NVFP4):
                stages.extend((("scale_rule", "power of two"), ("minimum_scale_exponent", -9), ("scale_cap", 448)))
            if integer:
                if four != tail_four:
                    stages.extend(
                        (
                            ("head_head_accumulator", "i32" if four else "i64"),
                            ("cross_accumulator", "i32"),
                            ("cross_fraction_bits", 10),
                            ("tail_tail_accumulator", ("i32" if tail_four else "i64") if degree > 1 else "none"),
                        )
                    )
                stages.extend(
                    (
                        ("padding", panel_k - k),
                        ("scale_encoding", "E8M0"),
                        ("residual_code_bits", (4 if tail_four else 8) if expansion else 0),
                        ("support_bytes", mask_bytes),
                        ("support_source", "live values after duplicate sums" if mask_bytes else "none"),
                        ("skip_granularity", 16 if mask_bytes else 0),
                        ("scale_validation", "last scale per group" if four else "each pair"),
                        ("overlap_check", ("before pairs" if four else "before dot") if mask_bytes else "none"),
                        ("operand_layout", "codes and scales by column then row"),
                        ("fused_update", 1),
                    )
                )
            elif expansion:
                stages.extend(
                    (
                        ("support_bytes", mask_bytes),
                        ("support_source", "live pairs after duplicate sums" if masked else "none"),
                        ("skip_granularity", 64 if masked else 0),
                        ("overlap_check", "warp OR within rows, block OR of live panels" if masked else "none"),
                        ("support_columns_per_bit", 2 if masked else 0),
                        ("tile_rule", "support" if masked else "shape" if tile_side <= 32 else "matrix unit"),
                        ("skip_invalid", "force live on full or nonfinite support" if masked else "none"),
                    )
                )
            panels_k = (k + panel_k - 1) // panel_k
            bodies = tuple(step.kernel.name for step in launches)
            for step in launches:
                stages.extend(step.parameters(shared=True))
            if packed_words:
                stages.extend(
                    (
                        ("fused_update", 1),
                        ("update_mode", "copy" if plain_gram else "affine"),
                        ("packing_zero_check", "warp positive-zero bits" if sparse else "none"),
                        ("packing_skip_columns", 32 if sparse else 0),
                    )
                )
            elif not integer:
                stages.extend(_FINISH_LAYOUT)
                if mixed:
                    stages.append(("cross_mapping", "full square"))
            stages.extend(
                (
                    ("tile_side", 16 if integer else tile_side),
                    ("mapping", "folded lower triangle"),
                    ("panels", panels_k),
                    ("scale_width", fmt.block[1]),
                    ("gram_output", "fused symmetric update" if integer or packed_words else "in place"),
                    ("workspace_bytes", scratch),
                    ("workspace_limit", SPARE_BYTES),
                    ("workspace_replay", "private when idle" if reuse else "fresh"),
                    ("cross_bytes", 4 * n * n if mixed else 0),
                )
            )
        elif grid is None:
            plan = _triangular.explain(source, out, dot) if direct else _update.explain(*update)
            (inferred,) = plan.grids
            stages.extend(inferred.parameters())
            stages.append(("shared_bytes", 0))
        if errors is not None:
            fold, verification_bytes = errors.plan()
            reduction = fold.bodies if fold is not None else ()
            if fold is not None:
                for index, (name, launch, shared) in enumerate(
                    zip(fold.bodies, fold.grids, fold.shared_bytes, strict=True)
                ):
                    prefix = f"reduce.{index}."
                    stages.append((prefix + "kernel", name))
                    stages.extend((prefix + key, value) for key, value in launch.parameters())
                    if shared is not None:
                        stages.append((prefix + "shared_bytes", shared))
            if verification is not None:
                bodies += (_verify.name, *reduction)
                stages.extend(
                    (
                        *verification.parameters(shared=True),
                        ("verify.mapping", "folded lower triangle"),
                        ("verify.tile_side", 16),
                        ("verify.reduction", "block maximum"),
                        ("verify.maxima_per_block", 2 if refine else 1),
                    )
                )
            stages.extend(
                (
                    ("reduction_phases", len(reduction)),
                    ("verification", "max absolute error"),
                    ("reference", reference_name),
                    ("refinement", "round reference on miss" if refine else "none"),
                    ("verification_bytes", verification_bytes),
                )
            )
        decision = Decision(
            operands=(structure(x),) if c is None else (structure(x), structure(c)),
            target=device.target.arch,
            mode="call",
            operation="syrk",
            algorithm=algorithm,
            output_dtype="f32",
            order=(algorithm,),
            refused=tuple(
                (name, reason)
                for name, reason in (
                    ("packed register panels", ", ".join(c.name for c in word_checks if not c.passed)),
                    ("inline row panels", row_skipped),
                    ("inline ELL panels", ell_skipped),
                    ("inline BSR panels", bsr_skipped),
                    ("paired register panels", pair_skipped),
                    ("checked register panels", skipped),
                    ("tiled row intersection", missed),
                )
                if reason
            ),
            policy="declared storage",
            implementation=body,
            bodies=bodies,
            parameters=(
                *device.target.adoption("syrk"),
                *(
                    item
                    for check in (
                        *checks,
                        *panel_checks,
                        *ell_checks,
                        *bsr_checks,
                        *row_checks,
                        *pair_checks,
                        *exchange_checks,
                        *shared_checks,
                    )
                    for item in check.parameters()
                ),
                ("storage", fmt.name if fmt else name_of(values.dtype)),
                ("compute", "mxfp4 x mxfp8" if mixed else fmt.name if fmt else name_of(precision)),
                ("cross_instruction", cross_instruction),
                *(residual_plan if scaled else ()),
                ("accumulation", "f32"),
                ("correction", expansion.format.name if expansion else name_of(correction) if correction else "none"),
                ("symmetry", symmetry),
                (
                    "launch",
                    "lower tiles" if tiled or scaled else "triangular" if direct else "update",
                ),
                *stages,
                *_tile_parameters(
                    grid,
                    validation,
                    width,
                    native,
                    reuse,
                    scratch,
                    vote_bytes,
                    inline,
                    paired,
                    unroll,
                    interleaved,
                    block_side,
                    region,
                ),
                ("verified_interval", 16 if interval else 0),
                ("read_c", int(beta != 0)),
                ("read_x", int(alpha != 0)),
                (
                    "intersection",
                    "tile support, skip disjoint panels"
                    if masked
                    else "32-bit row support, skip empty halves"
                    if mask_bytes
                    else "verified merge or nested matches"
                    if not isinstance(x, Tensor) and not fmt
                    else "none",
                ),
                ("panel_k", panel_k if scaled else 0),
                ("instruction", instruction),
                ("target_error", str(target_error)),
            ),
        )
        scope = selected(start, decision)
    with scope:
        tile_checks = (
            _tile_checks(width // 16, region, panels, paired)
            if registers and tracing.active() and tracing.observing_branches()
            else ()
        )
        if region and grid is not None:
            guarded(
                gram_rows,
                source,
                out,
                regions,
                width // 16,
                _intersection,
                halves if dtype is T.f16 else bfloats,
                native,
                region,
                launch=grid,
                out=out,
                fallback="_intersection",
                groups=region * region,
                on_pass=tile_checks,
            )
        elif blocked and grid is not None:
            guarded(
                gram_bsr,
                source,
                out,
                tiles,
                width // 16,
                _intersection,
                halves if dtype is T.f16 else bfloats,
                native,
                block_side,
                launch=grid,
                out=out,
                fallback="_intersection",
                on_pass=tile_checks,
            )
        elif inline and grid is not None:
            guarded(
                gram_ell,
                source,
                out,
                tiles,
                width // 16,
                _intersection,
                halves if dtype is T.f16 else bfloats,
                _short_value if native or compact else _ell_value,
                native,
                compact,
                launch=grid,
                out=out,
                fallback="_intersection",
                on_pass=tile_checks,
            )
        elif validation is not None and grid is not None:
            assert validation.threads is not None
            shape = (tiles * 16, width) if native else (width, tiles * 16)
            packed = device._empty(T.u64, tiles, width * 8) if paired else device._empty(dtype, *shape)
            keys = device._empty(T.u32, tiles, width // 16 + int(not paired))
            if reuse:
                private_workspace(packed, keys)
            if paired:
                check_pairs(source, packed, keys, width, interleaved, launch=validation)
            else:
                check_tiles(source, packed, keys, 16, width, validation.threads, True, not native, launch=validation)
            guarded(
                gram_panels,
                source,
                packed,
                keys,
                out,
                tiles,
                width // 16,
                _grouped_triangle if grouped else _triangle,
                _intersection,
                halves if dtype is T.f16 else bfloats,
                native,
                paired,
                unroll,
                exchange,
                launch=grid,
                out=out,
                fallback="_intersection",
                on_pass=tile_checks,
            )
        elif grid is not None:
            guarded(
                _gram_tiles,
                source,
                out,
                tiles,
                width // 16,
                height,
                c,
                alpha,
                beta,
                diagonal_shift,
                upper,
                beta != 0,
                not direct,
                launch=grid,
                out=out,
                lanes=True,
                fallback=_intersection.name,
                on_pass=_ENTRY_CHECKS[width // 16],
                on_fallback=("ordered_merge",),
            )
        elif direct:
            _triangular(source, out, dot)
        elif scaled:
            for step in launches:
                step()
        else:
            _update(*update)
        if errors is not None and target_error is not None:
            begin = perf_counter_ns() if tracing.active() else 0
            if verification is not None:
                verification()
            errors.check("syrk", reference_name, target_error, begin)
        return out


_repeat = held(_execute)
