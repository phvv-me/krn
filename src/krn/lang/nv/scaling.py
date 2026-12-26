"""Pack a 64-column slice of compressed rows directly into scaled matrix operands."""

from ... import Kernel, Matrix, T, Vector, block, cg, grid, kernel, math, static_assert, warp
from ...la.sparse import gather_panel
from ...la.sparse.rows import PackedRows
from .instructions import redux_sync_or


@kernel
def block_scale(amax: T.f32, bad: bool, emax: T.i32) -> T.f32:
    """The MX scale of a block whose largest size is `amax`: 2^(floor(log2 amax) - emax), inside an e8m0."""
    if bad:
        return math.sqrt(T.f32(-1.0))
    if amax > 0.0:
        power = math.min(math.ilogb(amax) - emax, T.i32(127))
        return math.bitcast(T.i32(0x00400000) if power < -126 else (power + 127) << 23, T.f32)
    return T.f32(1.0)


@kernel
def sparse_pair(rows: PackedRows[T.f32], first: T.i64, columns: int = 64) -> tuple[T.f32, T.f32]:
    """Each lane owns two columns and sums duplicate entries in storage order."""
    row = T.i64(block.index().x)
    return gather_panel(rows, row, first, columns, True)


@kernel
def striped_pair(rows: PackedRows[T.f32], first: T.i64, columns: int) -> tuple[T.f32, T.f32]:
    """Check the entire row, then scatter only the requested interval."""
    return gather_panel(rows, T.i64(block.index().x), first, columns, True, True)


@kernel
def _quantize[C: T.fp, S: T.fp](
    value: T.f32, code_type: type[C], scale_type: type[S], run: int, cover: bool
) -> tuple[C, S, T.f32]:
    """Share a scale across one MX block or two independent NVFP4 half warps."""
    static_assert(run == 16 or run == 32, "scale width must be 16 or 32")
    peak = math.abs(value)
    invalid = T.u32(warp.ballot(math.isnan(value)))
    for shift in [1, 2, 4, 8]:
        peak = math.max(peak, warp.shfl_xor(peak, shift))
    if run == 32:
        peak = math.max(peak, warp.shfl_xor(peak, 16))
    else:
        invalid = (invalid >> (warp.lane() // 16 * 16)) & 65535
    if run == 32 or cover:
        divisor = block_scale(peak, invalid != 0, T.info(code_type).emax)
        if cover and peak > divisor * T.info(code_type).max:
            divisor *= 2.0
        if run == 16 and invalid == 0:
            divisor = math.min(math.max(divisor, T.f32(2.0**-9)), T.f32(448))
        stored = divisor.to(scale_type)
    else:
        stored = (peak / T.info(code_type).max).to(scale_type)
        if invalid != 0:
            stored = math.sqrt(T.f32(-1.0)).to(scale_type)
        divisor = stored.to(T.f32)
    normalized = value / divisor if divisor != 0.0 else T.f32(0)
    return normalized.to(code_type), stored, divisor


@kernel
def _encode[C: T.fp, S: T.fp](
    value: T.f32, index: T.i64, codes: Matrix[C], scales: Matrix[S], run: int, cover: bool
) -> tuple[C, T.f32]:
    code, stored, divisor = _quantize(value, codes.dtype, scales.dtype, run, cover)
    if index % run == 0:
        scales[block.index().x, index // run] = stored
    codes[block.index().x, index] = code
    return code, divisor


@kernel
def _start(columns: int) -> T.i64:
    static_assert(columns >= 64 and columns % 64 == 0, "complete 64-column panels")
    return T.i64(block.index().y) * columns


@kernel
def _panel(columns: int) -> T.i64:
    return T.i64(block.index().y) * (columns // 64) + T.i64(block.thread_rank() // 32)


@kernel
def _pack[C: T.fp, S: T.fp](
    value: T.f32, dtype: type[C], scale_type: type[S], run: int, cover: bool, skip: bool
) -> tuple[T.u32, T.u32]:
    """Pack a warp's 4-bit or 8-bit codes and its scale."""
    if skip and not warp.any(math.bitcast(value, T.u32) != 0):
        word = T.u32(0)
        empty = T.f32(1) if run == 32 or cover else T.f32(0)
        scale = empty.to(scale_type)
    else:
        code, scale, _ = _quantize(value, dtype, scale_type, run, cover)
        bits = T.info(dtype).bits
        word = T.u32(math.code_bits(code)) & ((1 << bits) - 1)
        for step in [1, 2]:
            word |= warp.shfl_xor(word, step) << (bits * step)
        if bits == 4:
            word |= warp.shfl_xor(word, 4) << 16
    return word, T.u32(math.code_bits(scale))


@kernel
def _pair(
    rows: Matrix[T.f32] | PackedRows[T.f32], load: Kernel[..., tuple[T.f32, T.f32]], padding: int, columns: int
) -> tuple[T.f32, T.f32]:
    if padding > 0 and T.i64(block.index().x) >= T.i64(grid.dim().x) - padding:
        lo, hi = T.f32(0), T.f32(0)
    else:
        lo, hi = load(rows, _start(columns), columns)
    return lo, hi


@kernel
def pack_fp8(
    rows: Matrix[T.f32] | PackedRows[T.f32],
    words: Matrix[T.u32],
    factors: Vector[T.u8],
    load: Kernel[..., tuple[T.f32, T.f32]],
    cover: bool,
    padding: int,
    columns: int,
    skip: bool,
    partial: bool,
) -> None:
    """Split each gathered panel into two consecutive 32-column MMA panels."""
    lo, hi = _pair(rows, load, padding, columns)
    lane = T.i64(warp.lane())
    for offset in [0, 1]:
        value = lo if offset == 0 else hi
        row = (2 * _panel(columns) + offset) * T.i64(grid.dim().x) + T.i64(block.index().x)
        word, scale = _pack(value, T.f8e4m3fn, T.e8m0, 32, cover, skip)
        if lane % 4 == 0 and (not partial or row < words.shape[0]):
            words[row, lane // 4] = word
        if lane == 0 and (not partial or row < factors.shape[0]):
            factors[row] = T.u8(scale)


@kernel
def pack_fp4[S: T.uint](
    rows: Matrix[T.f32] | PackedRows[T.f32],
    words: Matrix[T.u32],
    factors: Vector[S],
    load: Kernel[..., tuple[T.f32, T.f32]],
    cover: bool,
    padding: int,
    columns: int,
    skip: bool,
    partial: bool,
) -> None:
    """Gather one 64-column row panel and write eight MMA words plus its scales."""
    lo, hi = _pair(rows, load, padding, columns)
    row = _panel(columns) * T.i64(grid.dim().x) + T.i64(block.index().x)
    if factors.dtype.bits == 16:
        left, x = _pack(lo, T.f4e2m1, T.e8m0, 32, cover, skip)
        right, y = _pack(hi, T.f4e2m1, T.e8m0, 32, cover, skip)
    else:
        left, x = _pack(lo, T.f4e2m1, T.f8e4m3fn, 16, cover, skip)
        right, y = _pack(hi, T.f4e2m1, T.f8e4m3fn, 16, cover, skip)
    lane = T.i64(warp.lane())
    if lane % 8 == 0 and (not partial or row < words.shape[0]):
        words[row, lane // 8] = left
        words[row, lane // 8 + 4] = right
    if factors.dtype.bits == 32:
        x = (x & 127) | ((warp.shfl(x, 16) & 127) << 8)
        y = (y & 127) | ((warp.shfl(y, 16) & 127) << 8)
    if lane == 0 and (not partial or row < factors.shape[0]):
        factors[row] = (x | (y << (factors.dtype.bits // 2))).to(factors.dtype)


@kernel
def _write[C: T.fp, S: T.fp](
    values: tuple[T.f32, T.f32], codes: Matrix[C], scales: Matrix[S], run: int, cover: bool, columns: int
) -> None:
    index = _panel(columns) * 64 + T.i64(warp.lane())
    if index < codes.shape[1]:
        _encode(values[0], index, codes, scales, run, cover)
        _encode(values[1], index + 32, codes, scales, run, cover)


@kernel
def pack_scaled[C: T.fp, S: T.fp](
    rows: Matrix[T.f32] | PackedRows[T.f32],
    first: T.i64,
    codes: Matrix[C],
    scales: Matrix[S],
    run: int,
    load: Kernel[..., tuple[T.f32, T.f32]],
    cover: bool,
    columns: int,
) -> None:
    _write(load(rows, first + _start(columns), columns), codes, scales, run, cover, columns)


@kernel
def pack_mixed[C: T.fp, S: T.fp, D: T.fp, E: T.fp](
    rows: Matrix[T.f32] | PackedRows[T.f32],
    first: T.i64,
    codes: Matrix[C],
    scales: Matrix[S],
    finer: Matrix[D],
    factors: Matrix[E],
    load: Kernel[..., tuple[T.f32, T.f32]],
    cover: bool,
    columns: int,
) -> None:
    values = load(rows, first + _start(columns), columns)
    _write(values, codes, scales, 32, cover, columns)
    _write(values, finer, factors, 32, cover, columns)


@kernel
def dense_pair(x: Matrix[T.f32], first: T.i64, columns: int) -> tuple[T.f32, T.f32]:
    static_assert(columns == 64, "one warp per dense panel")
    row = T.i64(block.index().x)
    key = first + T.i64(warp.lane())
    return x[row, key], x[row, key + 32]


@kernel
def _residual[C: T.fp, S: T.fp](
    value: T.f32, index: T.i64, codes: Matrix[C], scales: Matrix[S], run: int, cover: bool
) -> T.f32:
    code, divisor = _encode(value, index, codes, scales, run, cover)
    residual = math.fma(-code.to(T.f32), divisor, value)
    if run == 16:
        residual *= 8.0
    return residual


@kernel
def panel_support(low: T.f32, high: T.f32) -> T.u32:
    """Fold adjacent pairs into one bit, reserving the full word for unsafe skips."""
    a = T.u32(warp.ballot(low != 0.0))
    b = T.u32(warp.ballot(high != 0.0))
    even = (a | (a >> 1)) & T.u32(0x55555555)
    odd = (b | (b << 1)) & T.u32(0xAAAAAAAA)
    invalid = warp.any(not math.isfinite(low) or not math.isfinite(high))
    return T.u32(0xFFFFFFFF) if invalid else even | odd


@kernel
def panel_overlap(left: T.u32, right: T.u32) -> bool:
    """Combine row masks across a warp. Unsafe support forces evaluation."""
    full = T.u32(0xFFFFFFFF)
    a = redux_sync_or(left, full)
    b = redux_sync_or(right, full)
    return (a & b) != 0 or a == full or b == full


@kernel
def live_panels(masks: Matrix[T.u32], p: T.i64, q: T.i64, panels: T.i64, side: int) -> T.u32:
    """All warps make the same skip decision, including for partial output tiles."""
    lane = T.i64(warp.lane()) % side
    last = T.i64(masks.shape[1]) - 1
    i, j = min(p * side + lane, last), min(q * side + lane, last)
    live = T.u32(0)
    for panel in range(panels):
        if panel_overlap(masks[panel, i], masks[panel, j]):
            live |= T.u32(1) << T.u32(panel)
    return cg.this_thread_block().reduce(live, cg.bit_or)


@kernel
def pack_expansion[C: T.fp, S: T.fp, D: T.fp, E: T.fp](
    rows: Matrix[T.f32] | PackedRows[T.f32],
    first: T.i64,
    codes: Matrix[C],
    scales: Matrix[S],
    tails: Matrix[D],
    factors: Matrix[E],
    run: int,
    load: Kernel[..., tuple[T.f32, T.f32]],
    cover: bool,
    masks: Matrix[T.u32] | None,
    masked: bool,
    columns: int = 64,
) -> None:
    """Each warp encodes two half panels, keeping successive residuals in registers."""
    panel = _panel(columns) * 64
    low, high = load(rows, first + _start(columns), columns)
    if panel < codes.shape[1]:
        if masked and masks is not None:
            bits = panel_support(low, high)
            if warp.lane() == 0:
                masks[panel // 64, block.index().x] = bits
        lane = panel + T.i64(warp.lane())
        left = _residual(low, lane, codes, scales, run, cover)
        right = _residual(high, lane + 32, codes, scales, run, cover)
        for step in range(tails.shape[1] // codes.shape[1]):
            offset = lane + step * codes.shape[1]
            left = _residual(left, offset, tails, factors, run, cover)
            right = _residual(right, offset + 32, tails, factors, run, cover)
