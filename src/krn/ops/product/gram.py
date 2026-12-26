"""Register tiles over checked compressed row groups."""

from ... import Kernel, Matrix, T, Vector, block, kernel, math, static_assert, warp
from ...la.sparse import Bsr, Ell, PackedRows
from ...lang.guards import mark_guard
from ...lang.nv.fragments import panel_pair, transposed_tile, word, word64


@kernel
def _triangle(index: T.i64, tiles: int) -> tuple[T.i64, T.i64]:
    """Fold a rectangle of width tiles + 1 into the diagonal and lower tiles."""
    p, q = index // (tiles + 1), index % (tiles + 1)
    if q > p:
        p, q = tiles - 1 - p, tiles - q
    return p, q


FOLDED_ROWS = 64


@kernel
def _grouped_triangle(index: T.i64, tiles: int) -> tuple[T.i64, T.i64]:
    """Traverse full strips by column. Keep the last incomplete strip in order."""
    span = FOLDED_ROWS * (tiles + 1)
    if index < tiles // (2 * FOLDED_ROWS) * span:
        first = index // span * span
        slot = index - first
        index = first + slot % FOLDED_ROWS * (tiles + 1) + slot // FOLDED_ROWS
    return _triangle(index, tiles)


@kernel
def _row_value[F: T.fp](values: Matrix[F], row: T.i64, k: T.i64) -> F:
    return values[row, k]


@kernel
def _staged[F: T.fp](values: Matrix[F], row: T.i64, k: T.i64) -> F:
    return values[k, row]


@kernel
def _full_tile[F: T.fp](
    values: Ell[F] | Matrix[F] | tuple[Vector[F], int, int, int],
    i: T.i64,
    j: T.i64,
    lane: T.i64,
    k: T.i64,
    other: T.i64,
    sums: list[T.f32],
    load: Kernel[..., T.fp],
) -> list[T.f32]:
    """Accumulate a 4 by 2 rectangle per lane in FP32."""
    for step in [s for s in range(16)]:
        a = [load(values, i + lane // 8 + r * 4, k + step).to(T.f32) for r in range(4)]
        b = [load(values, j + lane % 8 + c * 8, other + step).to(T.f32) for c in range(2)]
        sums = [math.fma(a[t // 2], b[t % 2], sums[t]) for t in range(8)]
    return sums


@kernel
def check_pairs[F: T.fp](
    x: PackedRows[F], values: Matrix[T.u64], keys: Matrix[T.u32], width: int, interleaved: bool
) -> None:
    """Validate one 16 by 16 panel and transpose pairs of adjacent FP32 values."""
    group, band = T.i64(block.index().x), T.i64(block.index().y)
    tid = T.i64(block.thread_rank())
    local = tid % 16 if interleaved else tid // 8
    row = group * 16 + local
    offset = (tid // 16 if interleaved else tid % 8) * 2
    live = min(row, T.i64(x.rows) - 1)
    begin, end = x.span(live)
    first, stop = x.span(group * 16)
    valid = end - begin == width and stop - first == width
    origin = T.i64(0)
    if valid:
        origin, _ = x.locate(group * 16, first + band * 16)
        cursor = begin + band * 16 + offset
        a, lo = x.locate(live, cursor)
        b, hi = x.locate(live, cursor + 1)
        valid = origin % 16 == 0 and a == origin + offset and b == a + 1
        values[group, band * 128 + offset * 8 + local] = word64(x.values[lo], x.values[hi])
    passed = block.all(valid)
    if tid == 0:
        keys[group, band] = T.u32(origin // 16 + 1) if passed else T.u32(0)


@kernel
def _paired_tile(
    values: Matrix[T.u64], i: T.i64, j: T.i64, lane: T.i64, band: T.i64, other: T.i64, sums: list[T.f32]
) -> list[T.f32]:
    """Read two K steps at once, retaining the scalar FMA order."""
    for step in [s for s in range(8)]:
        left = [values[i, band * 128 + step * 16 + lane // 8 + r * 4] for r in range(4)]
        right = [values[j, other * 128 + step * 16 + lane % 8 + c * 8] for c in range(2)]
        for shift in [s for s in range(2)]:
            a = [math.bitcast(T.u32(left[r] >> (shift * 32)), T.f32) for r in range(4)]
            b = [math.bitcast(T.u32(right[c] >> (shift * 32)), T.f32) for c in range(2)]
            sums = [math.fma(a[t // 2], b[t % 2], sums[t]) for t in range(8)]
    return sums


@kernel
def _store(out: Matrix[T.f32], i: T.i64, j: T.i64, value: T.f32) -> None:
    if j <= i and i < out.shape[0]:
        out[i, j] = value
        if i != j:
            out[j, i] = value


@kernel
def _diagonal[P: T.fp](
    out: Matrix[T.f32],
    panel: Ell[P] | Matrix[P] | tuple[Vector[P], int, int, int],
    load: Kernel[..., T.fp],
    i: T.i64,
    lane: T.i64,
    runs: int,
) -> None:
    """Sum squares separately in FP32 so the diagonal never inherits MMA rounding."""
    row = i + lane
    if lane < 16 and row < out.shape[0]:
        total = T.f32(0)
        for group in range(2 * runs):
            a = [load(panel, row, group * 8 + k).to(T.f32) for k in range(8)]
            b = [a[t] * a[t] + a[t + 4] * a[t + 4] for t in range(4)]
            total += (b[0] + b[1]) + (b[2] + b[3])
        out[row, row] = total


@kernel
def _mark_tile(
    marks: Matrix[T.u32], valid: bool, native: bool, i: T.i64, j: T.i64, direct: bool, groups: int = 1, live=True
) -> None:
    mark_guard(marks, valid, groups)
    if valid:
        mark_guard(marks, native and i == j and live, groups, 1)
        mark_guard(marks, direct, groups, 2)
        if groups > 1:
            mark_guard(marks, live, groups, 3)


@kernel
def _mark_bands[U: T.uint](marks: Matrix[T.u32], selected: U, runs: int, first: int, groups: int = 1) -> None:
    """Record the successful interval tests in stored order."""
    for band in range(runs):
        mark_guard(marks, (selected >> band) & 1 != 0, groups, first + band)


@kernel
def _complete[F: T.fp, P: T.fp | T.u64](
    x: PackedRows[F],
    out: Matrix[T.f32],
    i: T.i64,
    j: T.i64,
    lane: T.i64,
    sums: list[T.f32],
    valid: bool,
    intersection: Kernel[..., tuple[T.fp, T.fp]],
    native: bool,
    panel: Ell[F] | Matrix[P] | tuple[Vector[P], int, int, int],
    load: Kernel[..., T.fp],
    runs: int,
) -> None:
    """Write one symmetric tile or recompute it from the current rows."""
    if valid:
        if native and i == j:
            _diagonal(out, panel, load, i, lane, runs)
        for index, value in enumerate(sums):
            if native:
                row = i + lane // 4 + index % 4 // 2 * 8
                col = j + (lane % 4) * 2 + index % 2 + index // 4 * 8
                if col < row and row < out.shape[0]:
                    out[row, col] = value
                    out[col, row] = value
            else:
                row = i + lane // 8 + index // 2 * 4
                col = j + lane % 8 + index % 2 * 8
                _store(out, row, col, value)
    else:
        col = j + lane % 16
        for row in range(i + lane // 16, min(i + 16, out.shape[0]), 2):
            if col <= row:
                value, _ = intersection(x, row, col, T.f32, T.f32, False, T.f32)
                _store(out, row, col, value)


@kernel
def _store_quadrants(out: Matrix[T.f32], i: T.i64, j: T.i64, lane: T.i64, sums: list[T.f32]) -> None:
    """Write both orientations of four FP32 quadrants in eight-column strips."""
    row, col = lane // 8, lane % 8
    for tile in [t for t in range(4)]:
        r, c = i + tile // 2 * 8, j + tile % 2 * 8
        index = tile // 2 * 4 + tile % 2
        lo, hi = sums[index], sums[index + 2]
        out[r + row, c + col] = lo
        out[r + row + 4, c + col] = hi
        upper = col >= 4
        peer = warp.shfl_xor(lo if upper else hi, 4)
        dest = r + row + col // 4 * 4
        out[c + col % 4, dest] = peer if upper else lo
        out[c + col % 4 + 4, dest] = hi if upper else peer


@kernel
def _store_fragments(out: Matrix[T.f32], i: T.i64, j: T.i64, lane: T.i64, sums: list[T.f32]) -> None:
    """Write both orientations of a matrix-unit tile in runs of eight adjacent columns."""
    group, odd = lane // 4, lane // 4 % 2
    for part in [s for s in range(4)]:
        low, high = sums[part * 2], sums[part * 2 + 1]
        row = i + group + part % 2 * 8
        col = j + lane % 4 * 2 + part // 2 * 8
        peer = warp.shfl_xor(low if odd != 0 else high, 4)
        out[row - odd, col + odd] = peer if odd != 0 else low
        out[row - odd + 1, col + odd] = high if odd != 0 else peer
        out[col, row] = low
        out[col + 1, row] = high


@kernel
def _matching_runs(keys: Matrix[T.u32], p: T.i64, q: T.i64, lane: T.i64, runs: int) -> tuple[bool, T.u64, T.u64]:
    """Match each pair of half-warp groups. Validate the boundary between groups too."""
    side = p if lane < 16 else q
    half = lane % 16
    count = (runs + 15) // 16
    valid = True
    ids = [keys[side, half + 16 * i] if half + 16 * i < runs else T.u32(0) for i in range(count)]
    for group in [i for i in range(count)]:
        slot = half + 16 * group
        key = ids[group]
        previous = keys[side, max(0, min(slot, runs - 1) - 1)]
        ordered = key != 0 and (slot == 0 or previous < key)
        valid = valid and (slot >= runs or ordered)
    valid = warp.all(valid)
    left, right = T.u64(0), T.u64(0)
    for a in [i for i in range(count)]:
        for b in [j for j in range(count)]:
            key = ids[a] if lane < 16 else ids[b]
            peers = T.u32(warp.match_any(key))
            found = peers >> 16 if lane < 16 else peers & T.u32(65535)
            live = T.u32(warp.ballot(valid and key != 0 and found != 0))
            left |= T.u64(live & T.u32(65535)) << (16 * a)
            right |= T.u64(live >> 16) << (16 * b)
    return valid, left, right


@kernel
def _wide_runs(keys: Matrix[T.u32], p: T.i64, q: T.i64, lane: T.i64, runs: int) -> tuple[bool, T.u64, T.u64, bool]:
    """Match equal slots when successive pairs of IDs are strictly separated."""
    separated = True
    live = T.u64(0)
    for group in [i for i in range((runs + 31) // 32)]:
        index = lane + group * 32
        slot = min(index, runs - 1)
        a, b = keys[p, slot], keys[q, slot]
        prev = max(0, slot - 1)
        prior = max(keys[p, prev], keys[q, prev]) if slot > 0 else T.u32(0)
        separated = separated and min(a, b) > prior
        live |= T.u64(T.u32(warp.ballot(index < runs and a == b))) << (32 * group)
    aligned = block.all(separated)
    if aligned:
        valid, left, right = True, live, live
    else:
        valid, left, right = _matching_runs(keys, p, q, lane, runs)
    return valid, left, right, aligned


@kernel
def _matched_tile(values: Matrix[T.u64], p: T.i64, q: T.i64, lane: T.i64, left: T.u64, right: T.u64) -> list[T.f32]:
    a, b, c, d = T.f32(0), T.f32(0), T.f32(0), T.f32(0)
    e, f, g, h = T.f32(0), T.f32(0), T.f32(0), T.f32(0)
    for _ in range(math.popc(left)):
        band = T.i64(math.ffs(left)) - 1
        other = T.i64(math.ffs(right)) - 1
        totals = _paired_tile(values, p, q, lane, band, other, [a, b, c, d, e, f, g, h])
        a, b, c, d = totals[0], totals[1], totals[2], totals[3]
        e, f, g, h = totals[4], totals[5], totals[6], totals[7]
        left &= left - 1
        right &= right - 1
    return [a, b, c, d, e, f, g, h]


@kernel
def gram_panels[F: T.fp, P: T.fp | T.u64](
    x: PackedRows[F],
    values: Matrix[P],
    keys: Matrix[T.u32],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    triangle: Kernel[..., tuple[T.i64, T.i64]],
    intersection: Kernel[..., tuple[T.fp, T.fp]],
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native=False,
    paired=False,
    unroll=False,
    exchange=False,
    marks=0,
    observe=False,
) -> None:
    """A warp owns one lower tile. Recompute an invalid tile on the original rows."""
    static_assert(tiles > 0 and runs > 0, "nonempty row and interval groups")
    p, q = triangle(T.i64(block.index().x), tiles)
    lane = T.i64(block.thread_rank())
    i, j = p * 16, q * 16
    hits, peers_hit = T.u64(0), T.u64(0)
    if paired:
        static_assert(runs <= 64, "one bit per run")
        if runs > 16:
            valid, left, right, aligned = _wide_runs(keys, p, q, lane, runs)
            if observe:
                hits, peers_hit = left, right
                if valid:
                    mark_guard(marks, aligned, 1, 3 + 2 * runs)
            sums = _matched_tile(values, p, q, lane, left, right)
        else:
            half = lane % 16
            side = p if lane < 16 else q
            slot = min(half, runs - 1)
            key = keys[side, slot] if half < runs else T.u32(0)
            ordered = key != 0 and (slot == 0 or keys[side, max(0, slot - 1)] < key)
            valid = warp.all(half >= runs or ordered)
            peers = T.u32(warp.match_any(key))
            found = peers >> 16 if lane < 16 else peers & T.u32(65535)
            live = T.u32(warp.ballot(valid and half < runs and found != 0))
            if observe:
                hits, peers_hit = T.u64(live & T.u32(65535)), T.u64(live >> 16)
            if unroll:
                sums = [T.f32(0) for _ in range(8)]
                for band in [t for t in range(runs)]:
                    if (live >> band) & 1 != 0:
                        mask = warp.shfl(peers, band) >> 16
                        sums = _paired_tile(values, p, q, lane, band, T.i64(math.ffs(mask)) - 1, sums)
            else:
                sums = _matched_tile(values, p, q, lane, live & T.u32(65535), live >> 16)
    else:
        valid = keys[p, 0] != 0 and keys[q, 0] != 0
        static_assert(runs <= 32, "one warp lane per run")
        sums = [T.f32(0) for _ in range(8)]
        if valid:
            slot = min(lane, runs - 1)
            right = keys[q, slot + 1]
            ordered = slot == 0 or (keys[p, slot] < keys[p, slot + 1] and keys[q, slot] < right)
            valid = warp.all(ordered)
            if valid:
                for band in [t for t in range(runs)]:
                    match = T.u32(warp.ballot(lane < runs and keys[p, band + 1] == right))
                    if match != 0:
                        other = (T.i64(math.ffs(match)) - 1) * 16
                        if observe:
                            hits |= T.u64(1) << band
                            peers_hit |= T.u64(match)
                        if native:
                            sums = transposed_tile(values, i, j, lane, band * 16, other, sums, product, panel_pair)
                        else:
                            sums = _full_tile(values, i, j, lane, band * 16, other, sums, _staged)
    direct = exchange and valid and i > j and i + 16 <= out.shape[0]
    if observe:
        _mark_tile(marks, valid, native, i, j, direct)
        if valid:
            _mark_bands(marks, hits, runs, 3)
            _mark_bands(marks, peers_hit, runs, 3 + runs)
    if direct and native:
        _store_fragments(out, i, j, lane, sums)
    elif direct:
        _store_quadrants(out, i, j, lane, sums)
    else:
        _complete(x, out, i, j, lane, sums, valid, intersection, native, values, _row_value, runs)


@kernel
def _ell_value[F: T.fp](x: Ell[F], row: T.i64, k: T.i64) -> F:
    n = T.i64(x.rows)
    return x.values[min(row, n - 1) + k * n]


@kernel
def _short_value[F: T.fp](x: Ell[F], row: T.i64, k: T.i64) -> F:
    """The ELL plan bounds the entire stored panel to u32 slots."""
    return x.values[T.u32(min(row, T.i64(x.rows) - 1)) + T.u32(k) * x.rows]


@kernel
def _ell_pair[F: T.fp](x: Ell[F], row: T.i64, k: T.i64) -> T.u32:
    return word(_short_value(x, row, k), _short_value(x, row, k + 1))


@kernel
def _inline_runs[P: T.fp](
    panel: Ell[P] | tuple[Vector[P], int, int, int],
    keys: Vector[T.u32],
    begin: T.i64,
    stride: T.i64,
    blocks: int,
    runs: int,
    i: T.i64,
    j: T.i64,
    lane: T.i64,
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native: bool,
    load: Kernel[..., T.fp],
    pair: Kernel[..., T.u32],
    observe: bool,
) -> tuple[list[T.f32], bool, T.u32]:
    """Check every key and reject overlap across bands before committing matched products."""
    bad = T.u32(0)
    hits = T.u32(0)
    last = T.i64(-1)
    sums = [T.f32(0) for _ in range(8)]
    for band in [s for s in range(runs)]:
        offset = begin + band * blocks * stride
        start = keys[offset]
        left, right = warp.shfl(start, 0), warp.shfl(start, 16)
        origin = left if lane < 16 else right
        bad |= (start ^ origin) | (start & T.u32(blocks - 1))
        for d in [t for t in range(1, blocks)]:
            bad |= keys[offset + d * stride] ^ (origin + T.u32(d))
        first, second = T.i64(left), T.i64(right)
        if min(first, second) <= last:
            bad |= T.u32(1)
        last = max(first, second)
        if left == right:
            if observe:
                hits |= T.u32(1 << band)
            if native:
                sums = transposed_tile(panel, i, j, lane, band * 16, band * 16, sums, product, pair)
            else:
                sums = _full_tile(panel, i, j, lane, band * 16, band * 16, sums, load)
    return sums, warp.all(bad == 0), hits


@kernel
def gram_ell[F: T.fp](
    x: Ell[F],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    intersection: Kernel[..., tuple[T.fp, T.fp]],
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    load: Kernel[..., T.fp],
    native: bool,
    compact: bool,
    marks=0,
    observe=False,
) -> None:
    """Each half warp validates one group before using its 16 contiguous keys."""
    static_assert(runs > 0 and tiles > 0, "positive tile counts")
    p, q = _triangle(T.i64(block.index().x), tiles)
    i, j = p * 16, q * 16
    lane = T.i64(block.thread_rank())
    n = out.shape[0]
    row = min((i if lane < 16 else j) + lane % 16, n - 1)
    sums, valid, hits = _inline_runs(
        x, x.indices, row, n, 16, runs, i, j, lane, product, native, load, _ell_pair, observe
    )
    direct = compact and valid and i > j and i + 16 <= n
    if observe:
        _mark_tile(marks, valid, native, i, j, direct)
        if valid:
            _mark_bands(marks, hits, runs, 3)
    if direct:
        for index, value in enumerate(sums):
            r = i + lane // 8 + index // 2 * 4
            c = j + lane % 8 + index % 2 * 8
            out[r, c] = value
            out[c, r] = value
    else:
        _complete(x, out, i, j, lane, sums, valid, intersection, native, x, load, runs)


@kernel
def _blocked_value[P: T.fp](panel: tuple[Vector[P], int, int, int], row: T.i64, k: T.i64) -> P:
    values, n, side, width = panel
    r = min(row, n - 1)
    tile = (r // side) * width + (k // side) * side
    return values[(tile + r % side) * side + k % side]


@kernel
def _blocked_pair[P: T.fp](panel: tuple[Vector[P], int, int, int], row: T.i64, k: T.i64) -> T.u32:
    return word(_blocked_value(panel, row, k), _blocked_value(panel, row, k + 1))


@kernel
def gram_bsr[F: T.fp](
    x: Bsr[F],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    intersection: Kernel[..., tuple[T.fp, T.fp]],
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native: bool,
    side: int,
    marks=0,
    observe=False,
) -> None:
    """Validate live block rows and read their values directly into warp fragments."""
    static_assert(runs > 0 and tiles > 0 and side >= 2 and 16 % side == 0, "expected whole blocks per run")
    p, q = _triangle(T.i64(block.index().x), tiles)
    i, j = p * 16, q * 16
    lane = T.i64(block.thread_rank())
    n = out.shape[0]
    group = min((i if lane < 16 else j) + lane % 16, n - 1) // side
    blocks = 16 // side
    begin = group * (runs * blocks)
    aligned = T.i64(x.indptr[group]) == begin and T.i64(x.indptr[group + 1]) == begin + runs * blocks
    sums = [T.f32(0) for _ in range(8)]
    valid = warp.all(aligned)
    hits = T.u32(0)
    panel = (x.values, n, side, 16 * runs)
    if valid:
        sums, valid, hits = _inline_runs(
            panel,
            x.indices,
            begin,
            1,
            blocks,
            runs,
            i,
            j,
            lane,
            product,
            native,
            _blocked_value,
            _blocked_pair,
            observe,
        )
    if observe:
        _mark_tile(marks, valid, native, i, j, False)
        if valid:
            _mark_bands(marks, hits, runs, 3)
    _complete(x, out, i, j, lane, sums, valid, intersection, native, panel, _blocked_value, runs)


@kernel
def symmetric_value(
    c: Matrix[T.f32] | None, i: T.i64, j: T.i64, result: T.f32, beta: T.f32, shift: T.f32, *, upper: bool, add: bool
) -> T.f32:
    if add and c is not None:
        old = c[j, i] if upper else c[i, j]
        result = math.fma(beta, old.to(T.f32), result)
    if i == j:
        result += shift
    return result


@kernel
def store_symmetric(
    c: Matrix[T.f32] | None,
    out: Matrix[T.f32],
    i: T.i64,
    j: T.i64,
    result: T.f32,
    beta: T.f32,
    shift: T.f32,
    upper: bool,
    add: bool,
) -> None:
    result = symmetric_value(c, i, j, result, beta, shift, upper=upper, add=add)
    if i != j:
        out[j, i] = result
    out[i, j] = result


@kernel
def gram_rows[F: T.fp](
    x: PackedRows[F],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    intersection: Kernel[..., tuple[T.fp, T.fp]],
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native: bool,
    region: int,
    marks=0,
    observe=False,
) -> None:
    """Share validation of contiguous row spans across a square of warp products."""
    static_assert(region == 2 or region == 4, "expected two or four row groups")
    static_assert(runs > 0 and runs <= 2 and tiles > 0, "positive tiles and runs")
    p, q = _triangle(T.i64(block.index().x), tiles)
    tid = T.i64(block.thread_rank())
    lane, part = tid % 32, tid // 32
    n, width = out.shape[0], runs * 16
    local = tid // region
    start = (p if local < region * 16 else q) * (region * 16)
    row = min(n - 1, start + local % (region * 16))
    pos, valid = x.peer_span(row, T.i64(0), T.i64(0), T.i64(width))
    valid = valid and pos == row * width
    bad = T.i64(0)
    for s in [t for t in range(runs * 16 // region)]:
        if native:
            slot = tid % region + s * region
        else:
            offset = tid + s * (32 * region * region)
            owner = offset // width
            base = (p if owner < region * 16 else q) * (region * 16)
            row = min(n - 1, base + owner % (region * 16))
            slot = offset % width
        first = row // 16 * 16
        key, _ = x.locate(row, row * width + slot)
        origin, _ = x.locate(first, first * width + slot // 16 * 16)
        bad |= (key ^ (origin + slot % 16)) | (origin & 15)
    valid = block.all(valid and bad == 0)
    i = p * region * 16 + part // region * 16
    j = q * region * 16 + part % region * 16
    panel = (x.values, n, 1, width)
    hits = T.u32(0)
    sums = [T.f32(0) for _ in range(8)]
    last = T.i64(-1)
    for band in [s for s in range(runs)]:
        left, _ = x.locate(i, min(i, n - 1) * width + band * 16)
        right, _ = x.locate(j, min(j, n - 1) * width + band * 16)
        valid = valid and min(left, right) > last
        last = max(left, right)
        if left == right:
            if observe:
                hits |= T.u32(1 << band)
            if native:
                sums = transposed_tile(panel, i, j, lane, band * 16, band * 16, sums, product, _blocked_pair)
            else:
                sums = _full_tile(panel, i, j, lane, band * 16, band * 16, sums, _blocked_value)
    if observe:
        _mark_tile(marks, valid, native, i, j, False, region * region, j <= i and i < n)
        if valid:
            _mark_bands(marks, hits, runs, 4, region * region)
    _complete(x, out, i, j, lane, sums, valid, intersection, native, panel, _blocked_value, runs)
