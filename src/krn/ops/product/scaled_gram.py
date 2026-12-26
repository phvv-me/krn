"""Stream scaled row panels through a lower triangular Gram grid."""

from collections.abc import Iterator
from typing import Literal

from ... import Blocks, Matrix, T, Tensor, Vector, block, kernel, static_assert, warp, zeros
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import node
from ...la.sparse import PackedRows
from ...lang.nv.fragments import scaled_panel, word64
from ...lang.nv.scaling import (
    dense_pair,
    live_panels,
    pack_expansion,
    pack_fp4,
    pack_fp8,
    pack_mixed,
    pack_scaled,
    sparse_pair,
    striped_pair,
)
from ...quantization import Residuals
from ...runtime.api import Device
from ...runtime.words import as_words, word_access
from ...structure import Constraint
from ...types import MXFP4, MXFP8, NVFP4
from ..held import private_workspace
from ..launch import Launch
from .gram import _store, _triangle, store_symmetric

type Scaled = MXFP4 | NVFP4 | MXFP8


@node
class Panel:
    """A row of eight 32-bit words and the scales consumed with it."""

    fmt: Scaled
    depth: int
    scale_bits: int
    scale_word: type[T.Scalar]

    @classmethod
    def of(cls, fmt: Scaled) -> Panel:
        depth = 256 // fmt.elem.bits
        width = fmt.scale.bits * (depth // fmt.block[1])
        return cls(fmt, depth, width, {8: T.u8, 16: T.u16, 32: T.u32}[width])

    def count(self, groups: int) -> int:
        return groups * (64 // self.depth)


PANELS: dict[type[Scaled], Panel] = {kind: Panel.of(kind()) for kind in (MXFP4, MXFP8, NVFP4)}
BY_SCALE = {panel.scale_word: panel for panel in PANELS.values()}


@kernel
def packed_entries[S: T.uint](
    codes: Matrix[T.u32], scales: Vector[S], tiles: int, panels: int, striped: bool, unroll: int = 1
) -> Iterator[tuple[T.i64, T.i64, T.f32]]:
    """Four warps own four independent 32 by 32 output quadrants."""
    p, q = _triangle(T.i64(block.index().x), tiles)
    i, j, k, sums = _accumulate(codes, scales, codes, scales, p, q, tiles, tiles, panels, striped, unroll)
    for y, x, a, b in _pairs(i, j, k, sums):
        yield y, x, a
        yield y, x + 1, b


@kernel
def _accumulate[S: T.uint](
    codes: Matrix[T.u32],
    scales: Vector[S],
    other: Matrix[T.u32],
    factors: Vector[S],
    p: T.i64,
    q: T.i64,
    rows: int,
    cols: int,
    panels: int,
    striped: bool,
    unroll: int,
    height: int = 32,
) -> tuple[T.i64, T.i64, T.i64, list[T.f32]]:
    static_assert(scales.dtype.bits == factors.dtype.bits, "left and right scale words must match")
    tid = T.i64(block.thread_rank())
    g, k = tid % 32 // 4, tid % 4
    i, j = p * (2 * height) + height * (tid // 64) + g, q * 64 + 32 * (tid // 32 % 2)
    stride = T.i64(1 if striped else panels)
    sums = [T.f32(0) for _ in range(height)]
    for group in range(panels // unroll):
        for part in [t for t in range(unroll)]:
            panel = group * unroll + part
            r = (panel * (rows * 64) if striped else panel) + i * stride
            s = (panel * (cols * 64) if striped else panel) + (j + g) * stride
            lo = scaled_panel(codes, scales, other, factors, r, s, k, stride, sums, 0)
            hi = scaled_panel(codes, scales, other, factors, r + 16 * stride, s, k, stride, sums, 16)
            if height == 64:
                third = scaled_panel(codes, scales, other, factors, r + 32 * stride, s, k, stride, sums, 32)
                last = scaled_panel(codes, scales, other, factors, r + 48 * stride, s, k, stride, sums, 48)
                sums = [*lo, *hi, *third, *last]
            else:
                sums = [*lo, *hi]
    return i, j, k, sums


@kernel
def _pairs(
    i: T.i64, j: T.i64, k: T.i64, sums: list[T.f32], height: int = 32
) -> Iterator[tuple[T.i64, T.i64, T.f32, T.f32]]:
    """Two adjacent FP32 results per lane in each eight-column fragment."""
    for u in [t for t in range(height // 16)]:
        for v in [0, 1, 2, 3]:
            for r in [0, 1]:
                start = 16 * u + 4 * v + 2 * r
                yield i + 16 * u + 8 * r, j + 8 * v + 2 * k, sums[start], sums[start + 1]


@kernel
def packed_product[S: T.uint](
    codes: Matrix[T.u32],
    scales: Vector[S],
    other: Matrix[T.u32],
    factors: Vector[S],
    out: Matrix[T.f32] | Matrix[T.u64],
    rows: int,
    cols: int,
    panels: int,
    unroll: int,
    height: int,
) -> None:
    static_assert(height == 32 or height == 64, "invalid warp height")
    static_assert(unroll > 0 and 4 % unroll == 0, "invalid panel group")
    index = T.i64(block.index().x)
    p, q = index // cols, index % cols
    i, j, k, sums = _accumulate(codes, scales, other, factors, p, q, rows, cols, panels, True, unroll, height)
    for y, x, a, b in _pairs(i, j, k, sums, height):
        if out.dtype.bits == 64:
            if y < out.shape[0] and x // 2 < out.shape[1]:
                out[y, x // 2] = word64(a, b)
        else:
            if y < out.shape[0] and x < out.shape[1]:
                out[y, x] = a
            if y < out.shape[0] and x + 1 < out.shape[1]:
                out[y, x + 1] = b


@kernel
def _mirror_pairs(out: Matrix[T.u64], p: T.i64, q: T.i64, i: T.i64, j: T.i64, k: T.i64, sums: list[T.f32]) -> None:
    """Swap the two off-diagonal values in each lane pair's 2 by 2 square."""
    odd = i % 2
    for y, x, a, b in _pairs(i, j, k, sums):
        peer = warp.shfl_xor(a if odd != 0 else b, 4)
        mirror = word64(peer if odd != 0 else a, b if odd != 0 else peer)
        if p != q:
            out[y, x // 2] = word64(a, b)
            out[x + odd, y // 2] = mirror
        elif y >= x:
            out[y, x // 2] = word64(a, peer if y == x else b)
            if y > x + 1:
                out[x + odd, y // 2] = mirror


def gram_output(out: Tensor, fmt: Scaled, group: int, plain: bool, facts: list[tuple[str, str | int]]) -> Tensor:
    """Choose a typed store view while retaining the caller's FP32 allocation."""
    if not plain:
        reason = "affine update"
    elif out.device.target.arch != "sm_120a" or not (isinstance(fmt, MXFP8) or (isinstance(fmt, NVFP4) and group == 2)):
        reason = "no paired store profile"
    elif out.shape[0] % 64:
        reason = "partial output tile"
    else:
        reason = word_access(out)
    paired = reason == "aligned"
    facts.extend(
        (
            ("mirror_store", "warp pairs" if paired else "direct"),
            ("mirror_guard", "strict lower" if not paired else "diagonal pairs"),
            ("mirror_store_reason", reason),
            ("mirror_word_bits", 64 if paired else 32),
            ("mirror_lane_xor", 4 if paired else 0),
        )
    )
    return as_words(out) if paired else out


@kernel
def packed_gram[S: T.uint](
    codes: Matrix[T.u32],
    scales: Vector[S],
    out: Matrix[T.f32] | Matrix[T.u64],
    tiles: int,
    panels: int,
    unroll: int,
    plain: bool,
    c: Matrix[T.f32] | None,
    alpha: T.f32,
    beta: T.f32,
    shift: T.f32,
    upper: bool,
    add: bool,
) -> None:
    """Use each live lower entry once and reflect its FP32 value."""
    static_assert(unroll > 0 and 4 % unroll == 0, "invalid panel group")
    if out.dtype.bits == 64:
        p, q = _triangle(T.i64(block.index().x), tiles)
        i, j, k, sums = _accumulate(codes, scales, codes, scales, p, q, tiles, tiles, panels, True, unroll)
        _mirror_pairs(out, p, q, i, j, k, sums)
    else:
        for row, col, value in packed_entries(codes, scales, tiles, panels, True, unroll):
            if plain:
                _store(out, row, col, value)
            elif row >= col and row < out.shape[0]:
                store_symmetric(c, out, row, col, alpha * value, beta, shift, upper, add)


@kernel
def _scaled[C: T.fp, S: T.fp, D: T.fp, E: T.fp](
    codes: Matrix[C],
    scales: Matrix[S],
    other: Matrix[D],
    factors: Matrix[E],
    out: Matrix[T.f32],
    run: int,
    tiles: int,
    lower: bool,
    more: bool,
) -> None:
    index = T.i64(block.index().x)
    if lower:
        p, q = _triangle(index, tiles)
    else:
        p, q = index // tiles, index % tiles
    rows, cols = T.u32(p).tile(64), T.u32(q).tile(64)
    acc = zeros(T.f32, 64, 64)
    for step in range(codes.shape[1] // 64):
        first = T.u32(step)
        depth, runs = first.tile(64), first.tile(64 // run)
        acc += (
            codes[rows, depth].scaled(scales[rows, runs]) @ other[cols, depth].scaled(factors[cols, runs]).transpose()
        )
    if more:
        acc += out[rows, cols]
    out[rows, cols] = acc


@kernel
def _expanded[C: T.fp, S: T.fp, D: T.fp, E: T.fp](
    codes: Matrix[C],
    scales: Matrix[S],
    tails: Matrix[D],
    factors: Matrix[E],
    out: Matrix[T.f32],
    run: int,
    tiles: int,
    more: bool,
    side: int,
    masks: Matrix[T.u32] | None,
    masked: bool,
    degree: int,
    capped: bool,
) -> None:
    """Sum products of equal degree, highest first. NVFP4 uses Horner evaluation at 1/8."""
    p, q = _triangle(T.i64(block.index().x), tiles)
    rows, cols = T.u32(p).tile(side), T.u32(q).tile(side)
    acc = zeros(T.f32, side, side)
    panels = codes.shape[1] // 64
    count = tails.shape[1] // codes.shape[1]
    live = T.u32(0xFFFFFFFF)
    if masked and masks is not None:
        live = live_panels(masks, p, q, panels, side)
    for step in range(degree):
        i = degree - step - 1
        for panel in range(panels):
            use = ((live >> T.u32(panel)) & 1) if masked else T.u32(1)
            for _ in range(use):
                depth, runs = T.u32(panel).tile(64), T.u32(panel).tile(64 // run)
                edge = 0 if capped and i >= count else 1
                for _edge in range(edge):
                    offset = T.u32(i * panels + panel)
                    a, b = offset.tile(64), offset.tile(64 // run)
                    acc += (
                        codes[rows, depth].scaled(scales[rows, runs])
                        @ tails[cols, a].scaled(factors[cols, b]).transpose()
                    )
                    acc += (
                        tails[rows, a].scaled(factors[rows, b])
                        @ codes[cols, depth].scaled(scales[cols, runs]).transpose()
                    )
                begin = max(0, i - count) if capped else 0
                end = min(i, count) if capped else i
                for j in range(begin, end):
                    left = T.u32(j * panels + panel)
                    right = T.u32((i - 1 - j) * panels + panel)
                    c, d = left.tile(64), left.tile(64 // run)
                    e, f = right.tile(64), right.tile(64 // run)
                    acc += tails[rows, c].scaled(factors[rows, d]) @ tails[cols, e].scaled(factors[cols, f]).transpose()
        if run == 16:
            acc = acc * 0.125
    for panel in range(panels):
        use = ((live >> T.u32(panel)) & 1) if masked else T.u32(1)
        for _ in range(use):
            depth, runs = T.u32(panel).tile(64), T.u32(panel).tile(64 // run)
            acc += (
                codes[rows, depth].scaled(scales[rows, runs])
                @ codes[cols, depth].scaled(scales[cols, runs]).transpose()
            )
    if more:
        acc += out[rows, cols]
    out[rows, cols] = acc


def packing_group(
    device: Device, chunk: int, packed_words: bool, parameters: list[tuple[str, str | int]]
) -> tuple[int, bool]:
    """Balance whole panels across the fewest row scans that fit the block."""
    cap = 1024 if packed_words and device.target.arch == "sm_120a" else 512
    available = device.adapter.limits.max_threads_per_block or 0
    limit = min(cap, available)
    wide = Constraint("row_pack_threads", chunk * 32, minimum=64 if packed_words else 128, maximum=limit)
    parameters.extend(wide.parameters())
    parameters.extend((("pack_thread_cap", cap), ("pack_device_limit", available)))
    if wide.passed:
        return chunk, False
    if chunk * 32 > limit and limit >= 128:
        stripes = ceildiv(chunk, limit // 32)
        return ceildiv(chunk, stripes), True
    return 1, False


def packing_parameters(
    sparse: bool, columns: int, group: int, striped: bool, chunk: int, packing: Blocks | None
) -> tuple[tuple[str, str | int], ...]:
    return (
        ("packing_columns", columns),
        (
            "packing_load",
            "striped scatter or cursor masks"
            if striped
            else "checked scatter or cursor masks"
            if group > 1
            else "cursor masks"
            if sparse
            else "direct",
        ),
        ("scatter_slots", columns // 2 if group > 1 else 0),
        (
            "scatter_check",
            "keys strictly increase" if striped else "length fits and keys strictly increase" if group > 1 else "none",
        ),
        *(
            (
                ("packing_stripes", packing.y),
                ("packing_idle_warps", group * packing.y - chunk),
                ("scatter_passes", "ceil(live slots / block threads)"),
            )
            if striped and packing
            else ()
        ),
        ("packing_batch", 32 if sparse else 0),
        ("packing_order", "storage order" if sparse else "none"),
        ("packing_scratch_bytes", 4 * (columns + 32) if sparse else 0),
    )


def _capacity(device: Device, registers: int) -> int:
    """Register-limited 128-thread blocks across all SMs, in eight-register allocation units."""
    limits = device.adapter.limits
    footprint = 128 * ceildiv(registers, 8) * 8
    return (limits.compute_units or 0) * ((limits.registers_per_multiprocessor or 0) // footprint)


def _wave_limit(device: Device, blocks: int, facts: list[tuple[str, str | int]], rectangle: bool) -> tuple[int, int]:
    """Estimate how many grouped blocks fit in the single-panel grid's waves."""
    facts.append(("panel_registers_per_unit", device.adapter.limits.registers_per_multiprocessor or 0))

    def waves(name: str, estimate: int) -> tuple[int, int]:
        capacity = _capacity(device, estimate)
        count = ceildiv(blocks, capacity) if capacity else 0
        facts.extend(
            (
                (f"panel_{name}_register_estimate", estimate),
                (f"panel_{name}_capacity", capacity),
                (f"panel_{name}_waves", count),
            )
        )
        return count, capacity

    count, _ = waves("single", 96)
    _, pair = waves("pair", 128)
    return count * pair, waves("quad", 168)[1] if rectangle else 0


def panel_group(
    device: Device,
    fmt: Scaled,
    blocks: int,
    panels: int,
    store: Literal["gram", "scalar", "paired"],
    facts: list[tuple[str, str | int]],
) -> int:
    """Group independent loads only when the grid can afford the extra registers."""
    units = device.adapter.limits.compute_units or 0
    supported = device.target.arch == "sm_120a" and (store != "scalar" or isinstance(fmt, MXFP8))
    symmetric = store == "gram"
    waves = supported and (store == "paired" or (symmetric and isinstance(fmt, NVFP4)))
    if waves:
        limit, quad = _wave_limit(device, blocks, facts, not symmetric)
    else:
        limit = quad = (3 if symmetric else 2) * units
    if not symmetric:
        if isinstance(fmt, MXFP8):
            quad = min(quad, 2 * units)
        facts.append(("panel_quad_block_limit", quad))
    minimum = 8 if waves else 2
    group = 1
    if not supported:
        reason = "no grouping profile for target and product"
    elif panels % 2:
        reason = "incomplete panel pair"
    elif panels < minimum:
        reason = "short panel loop"
    elif not limit:
        reason = "missing device capacity"
    elif blocks > limit:
        reason = "pair adds a grid wave" if waves else "grid exceeds grouping limit"
    elif symmetric or panels % 4 or blocks > quad:
        group = 2
        reason = "pair fits existing waves" if waves else "pair fits grouping limit"
    else:
        group = 4
        reason = "four panels fit one wave" if waves else "four panels fit grouping limit"
    facts.extend(
        (
            ("panel_group_target", int(supported)),
            ("panel_group_units", units),
            ("panel_group_block_limit", limit),
            ("panel_group_blocks", blocks),
            ("panel_group_min_panels", minimum),
            ("panel_group_max", 2 if symmetric else 4),
            ("panel_group_reason", reason),
            ("panel_group", group),
        )
    )
    return group


def product_output(
    out: Tensor, fmt: Scaled, rows: int, cols: int, panels: int, facts: list[tuple[str, str | int]]
) -> tuple[Tensor, int, int]:
    """Only widen stores for whole aligned pairs, including a partial final tile."""
    device = out.device
    reason = word_access(out) if device.target.arch == "sm_120a" else "no paired store profile"
    paired = reason == "aligned"
    facts.extend((("store_word_bits", 64 if paired else 32), ("store_reason", reason)))
    blocks = rows * cols
    if paired and not isinstance(fmt, MXFP4):
        estimate = 152 if isinstance(fmt, MXFP8) else 154
        capacity = _capacity(device, estimate)
        checks = (
            Constraint("row_tile_remainder", rows % 2, maximum=0),
            Constraint("tall_panels", panels, minimum=8),
            Constraint("tall_grid", blocks, minimum=_capacity(device, 128) + 1, maximum=2 * capacity),
        )
        facts.extend((("tall_register_estimate", estimate), ("tall_capacity", capacity)))
        for check in checks:
            facts.extend(check.parameters())
        refused = next((check.name for check in checks if not check.passed), None)
        if refused is None:
            facts.extend(
                (
                    ("tile_reason", "reuse columns across row tiles"),
                    ("panel_registers_per_unit", device.adapter.limits.registers_per_multiprocessor or 0),
                    ("panel_group", 1),
                    ("panel_group_reason", "single panel tall tile"),
                    ("panel_group_blocks", blocks // 2),
                )
            )
            return as_words(out), 1, 64
        facts.append(("tile_reason", refused))
    else:
        facts.append(("tile_reason", "no tall tile profile"))
    group = panel_group(device, fmt, blocks, panels, "paired" if paired else "scalar", facts)
    return (as_words(out) if paired else out), group, 32


def word_parameters(fmt: Scaled, groups: int) -> tuple[tuple[str, str | int], ...]:
    """Map each gathered 64-column group to warp instructions."""
    bits = fmt.elem.bits
    panel = PANELS[type(fmt)]
    return (
        ("operand_layout", "panel, row, word"),
        ("codes_per_word", 32 // bits),
        ("mma_depth", panel.depth),
        ("mma_panels", panel.count(groups)),
        ("scale_word_bits", panel.scale_bits),
    )


def scaled_words(
    x: Tensor | PackedRows, packing: Blocks, width: int, fmt: Scaled, cover: bool, reuse: bool
) -> tuple[Launch, Tensor, Tensor]:
    """Allocate a complete operand and describe the launch that fills it."""
    sparse = isinstance(x, PackedRows)
    values = x.values if isinstance(x, PackedRows) else x
    n = int(x.rows) if isinstance(x, PackedRows) else x.shape[0]
    rows = ceildiv(n, 64) * 64
    columns = 2 * (packing.threads or 32)
    load = dense_pair if not sparse else striped_pair if 64 < columns < width else sparse_pair
    panel = PANELS[type(fmt)]
    byte = isinstance(fmt, MXFP8)
    size = (width // panel.depth) * rows
    words = values.device._empty(T.u32, size, 8)
    factors = values.device._empty(panel.scale_word, size)
    if reuse:
        private_workspace(words, factors)
    args = (x, words, factors, load, cover, rows - n, columns, sparse, width % columns != 0)
    return Launch("pack.0.", pack_fp8 if byte else pack_fp4, args, packing), words, factors


def scaled_gram(
    x: Tensor | PackedRows,
    fmt: Scaled,
    gram: Tensor,
    grid: Blocks,
    cross_grid: Blocks | None,
    packing: Blocks,
    width: int,
    reuse: bool,
    expansion: Residuals | None,
    side: int,
    cover: bool,
    masked: bool,
    packed_update: tuple[bool, Tensor | None, float, float, float, bool, bool] | None,
    unroll: int,
) -> tuple[list[Launch], Tensor | None]:
    """Build all stages against one set of panel buffers. Only the cross correction needs a second output."""
    run = fmt.block[1]
    n = gram.shape[0]
    k = x.shape[1] if isinstance(x, Tensor) else int(x.columns)
    device = gram.device
    columns = 2 * (packing.threads or 32)
    tiles = (n + side - 1) // side
    stages: list[Launch] = []
    load = dense_pair if isinstance(x, Tensor) else striped_pair if 64 < columns < width else sparse_pair
    if packed_update is not None:
        panels = width // PANELS[type(fmt)].depth
        stage, words, factors = scaled_words(x, packing, width, fmt, cover, reuse)
        stages.append(stage)
        args = (words, factors, gram, tiles, panels, unroll, *packed_update)
        stages.append(Launch("", packed_gram, args, grid))
        return stages, None
    codes = device._empty(T.f8e4m3fn if isinstance(fmt, MXFP8) else T.f4e2m1, n, width)
    scales = device._empty(T.f8e4m3fn if isinstance(fmt, NVFP4) else T.e8m0, n, width // run)
    q = codes, scales
    if expansion is not None:
        length = width * (expansion.plane_count - 1)
        tails = device._empty(T.f8e4m3fn if expansion.format is MXFP8 else T.f4e2m1, n, length)
        factors = device._empty(scales.dtype, n, length // run)
        masks = (device._empty(T.u32, width // 64, n),) if masked else ()
        support = (masks[0] if masks else None, masked)
        if reuse:
            private_workspace(*q, tails, factors, *masks)
        for index, first in enumerate(range(0, k, width)):
            stages.append(
                Launch(
                    f"pack.{index}.",
                    pack_expansion,
                    (x, first, *q, tails, factors, run, load, cover, *support, columns),
                    packing,
                )
            )
            stages.append(
                Launch(
                    f"gram.{index}.",
                    _expanded,
                    (
                        *q,
                        tails,
                        factors,
                        gram,
                        run,
                        tiles,
                        first > 0,
                        side,
                        *support,
                        expansion.degree,
                        expansion.plane_count <= expansion.degree,
                    ),
                    grid,
                )
            )
        return stages, None
    extra = (
        (device._empty(T.f8e4m3fn, n, width), device._empty(T.e8m0, n, width // run), device._empty(T.f32, n, n))
        if cross_grid is not None
        else None
    )
    if reuse:
        private_workspace(*q, *(extra or ()))
    for index, first in enumerate(range(0, k, width)):
        prefix = f"pack.{index}."
        if extra is None:
            stages.append(Launch(prefix, pack_scaled, (x, first, *q, run, load, cover, columns), packing))
        else:
            stages.append(Launch(prefix, pack_mixed, (x, first, *q, extra[0], extra[1], load, cover, columns), packing))
        stages.append(Launch(f"gram.{index}.", _scaled, (*q, *q, gram, run, tiles, True, first > 0), grid))
        if extra is not None and cross_grid is not None:
            finer, factors, cross = extra
            stages.append(
                Launch(
                    f"cross.{index}.", _scaled, (*q, finer, factors, cross, run, tiles, False, first > 0), cross_grid
                )
            )
    return stages, extra[2] if extra else None
