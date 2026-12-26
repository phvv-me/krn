"""Kernels of X Xᵀ: tiles of a dense X, and over packed rows one dot a pair of rows, or tiles of 16 by 16 pairs over
runs of 16 columns."""

from ... import (
    Kernel,
    Matrix,
    T,
    Vector,
    block,
    items,
    kernel,
    math,
    pipelined,
    shared_array,
    static_assert,
    warp,
    zeros,
)
from ...frontend.memory import arange
from ...la.sparse import Bsr, Ell, PackedRows
from ...lang.nv.fragments import panel_pair, transposed_tile, word


@kernel
def _dot_unordered[F: T.fp](x: PackedRows[F], i: T.i64, j: T.i64) -> T.f32:
    total = T.f32(0)
    start, end = x.span(j)
    for k, a in x.row(i):
        for cursor in range(start, end):
            column, slot = x.locate(j, cursor)
            if T.i64(k) == column:
                total = math.fma(a.to(T.f32), x.values[slot].to(T.f32), total)
    return total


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
def merged_dot[F: T.fp](x: PackedRows[F], i: T.i64, j: T.i64) -> T.f32:
    """Merge two rows of ascending columns, or match every pair of their entries where one is out of order."""
    left, end, first = _span(x, i)
    right, stop, second = _span(x, j)
    total = T.f32(0)
    if first and second:
        for _ in range((end - left) + (stop - right)):
            if left < end and right < stop:
                p, a = x.locate(i, left)
                q, b = x.locate(j, right)
                if p == q:
                    total = math.fma(x.values[a].to(T.f32), x.values[b].to(T.f32), total)
                if p <= q:
                    left += 1
                if q <= p:
                    right += 1
    else:
        total = _dot_unordered(x, i, j)
    return total


@kernel
def aligned_dot[F: T.fp](x: PackedRows[F], i: T.i64, j: T.i64) -> T.f32:
    """Zip equal-length aligned runs. Validate both rows before accepting the partial sum."""
    left, end = x.span(i)
    right, stop = x.span(j)
    length = end - left
    valid = length == stop - right and length % 16 == 0
    total = T.f32(0)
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
                    total = math.fma(x.values[a].to(T.f32), x.values[b].to(T.f32), total)
    if not valid:
        total = merged_dot(x, i, j)
    return total


@kernel
def gram_pairs[F: T.fp](x: PackedRows[F], out: Matrix[T.f32], dot: Kernel[..., T.f32]) -> None:
    """One dot a pair of rows of the lower triangle."""
    for i, j in items(out):
        if i >= j:
            _store(out, i, j, dot(x, i, j))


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
def gram_tiles[F: T.fp](x: PackedRows[F], out: Matrix[T.f32], tiles: int, runs: int, height: int) -> None:
    """Reuse verified packed rows across all sixteen columns of a triangular tile."""
    static_assert(runs >= 1 and runs <= 4 and tiles > 0, "one to four intervals per tile row")
    p, q = triangle(T.i64(block.index().x), tiles)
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
    if j <= i and i <= last:
        total = T.f32(0)
        prior = T.u32(0)
        valid = True
        for band in [t for t in range(runs)]:
            u, v = first[band][a], second[band][b]
            valid = valid and min(u, v) > prior
            prior = max(u, v)
            if u == v:
                for k in [t for t in range(16)]:
                    total = math.fma(left[band][a * 17 + k], right[band][b * 17 + k], total)
        if not valid:
            total = merged_dot(x, i, j)
        out[i, j] = total
        if i != j:
            out[j, i] = total


@kernel
def triangle(index: T.i64, tiles: int) -> tuple[T.i64, T.i64]:
    """Fold a rectangle of width tiles + 1 into the diagonal and lower tiles."""
    p, q = index // (tiles + 1), index % (tiles + 1)
    if q > p:
        p, q = tiles - 1 - p, tiles - q
    return p, q


@kernel
def gram_dense[E: T.fp, C: T.fp, D: T.fp](
    x: Matrix[E],
    turned: Matrix[E],
    c: Matrix[C],
    out: Matrix[D],
    first: T.i64,
    tiles: int,
    alpha: T.f32,
    beta: T.f32,
    side=32,
    step=16,
    added=False,
) -> None:
    """One tile of the lower half of alpha X Xᵀ + beta C a block, and its mirror. `turned` is X read as Xᵀ, and `c` is
    read where `added`."""
    p, q = triangle(first + block.index().x, tiles)
    row, col = p * side, q * side
    acc = zeros(side, side)
    for ks in pipelined(x.shape[1], step):
        acc += x[row : row + side, ks] @ turned[ks, col : col + side]
    acc = acc * alpha
    if added:
        acc += c[row : row + side, col : col + side].to(acc.dtype) * beta
    if p == q:
        lower = arange(side, 0, rank=2) >= arange(side, 1, rank=2)
        out[row : row + side, col : col + side] = math.where(lower, acc, acc.transpose())
    else:
        out[row : row + side, col : col + side] = acc
        out[col : col + side, row : row + side] = acc.transpose()


FOLDED_ROWS = 64


@kernel
def grouped_triangle(index: T.i64, tiles: int) -> tuple[T.i64, T.i64]:
    """Traverse full strips by column. Keep the last incomplete strip in order."""
    span = FOLDED_ROWS * (tiles + 1)
    if index < tiles // (2 * FOLDED_ROWS) * span:
        first = index // span * span
        slot = index - first
        index = first + slot % FOLDED_ROWS * (tiles + 1) + slot // FOLDED_ROWS
    return triangle(index, tiles)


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
def _complete[F: T.fp, P: T.fp | T.u64](
    x: PackedRows[F],
    out: Matrix[T.f32],
    i: T.i64,
    j: T.i64,
    lane: T.i64,
    sums: list[T.f32],
    valid: bool,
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
                _store(out, row, col, merged_dot(x, row, col))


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
def gram_panels[F: T.fp, P: T.fp](
    x: PackedRows[F],
    values: Matrix[P],
    keys: Matrix[T.u32],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    folded: Kernel[..., tuple[T.i64, T.i64]],
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native=False,
    exchange=False,
) -> None:
    """A warp owns one lower tile. Recompute an invalid tile on the original rows."""
    static_assert(tiles > 0 and runs > 0 and runs <= 32, "nonempty row groups and one warp lane per run")
    p, q = folded(T.i64(block.index().x), tiles)
    lane = T.i64(block.thread_rank())
    i, j = p * 16, q * 16
    valid = keys[p, 0] != 0 and keys[q, 0] != 0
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
                    if native:
                        sums = transposed_tile(values, i, j, lane, band * 16, other, sums, product, panel_pair)
                    else:
                        sums = _full_tile(values, i, j, lane, band * 16, other, sums, _staged)
    direct = exchange and valid and i > j and i + 16 <= out.shape[0]
    if direct and native:
        _store_fragments(out, i, j, lane, sums)
    elif direct:
        _store_quadrants(out, i, j, lane, sums)
    else:
        _complete(x, out, i, j, lane, sums, valid, native, values, _row_value, runs)


@kernel
def ell_value[F: T.fp](x: Ell[F], row: T.i64, k: T.i64) -> F:
    n = T.i64(x.rows)
    return x.values[min(row, n - 1) + k * n]


@kernel
def short_value[F: T.fp](x: Ell[F], row: T.i64, k: T.i64) -> F:
    """The ELL plan bounds the entire stored panel to u32 slots."""
    return x.values[T.u32(min(row, T.i64(x.rows) - 1)) + T.u32(k) * x.rows]


@kernel
def _ell_pair[F: T.fp](x: Ell[F], row: T.i64, k: T.i64) -> T.u32:
    return word(short_value(x, row, k), short_value(x, row, k + 1))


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
) -> tuple[list[T.f32], bool]:
    """Check every key and reject overlap across bands before committing matched products."""
    bad = T.u32(0)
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
            if native:
                sums = transposed_tile(panel, i, j, lane, band * 16, band * 16, sums, product, pair)
            else:
                sums = _full_tile(panel, i, j, lane, band * 16, band * 16, sums, load)
    return sums, warp.all(bad == 0)


@kernel
def gram_ell[F: T.fp](
    x: Ell[F],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    load: Kernel[..., T.fp],
    native: bool,
    compact: bool,
) -> None:
    """Each half warp validates one group before using its 16 contiguous keys."""
    static_assert(runs > 0 and tiles > 0, "positive tile counts")
    p, q = triangle(T.i64(block.index().x), tiles)
    i, j = p * 16, q * 16
    lane = T.i64(block.thread_rank())
    n = out.shape[0]
    row = min((i if lane < 16 else j) + lane % 16, n - 1)
    sums, valid = _inline_runs(x, x.indices, row, n, 16, runs, i, j, lane, product, native, load, _ell_pair)
    direct = compact and valid and i > j and i + 16 <= n
    if direct:
        for index, value in enumerate(sums):
            r = i + lane // 8 + index // 2 * 4
            c = j + lane % 8 + index % 2 * 8
            out[r, c] = value
            out[c, r] = value
    else:
        _complete(x, out, i, j, lane, sums, valid, native, x, load, runs)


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
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native: bool,
    side: int,
) -> None:
    """Validate live block rows and read their values directly into warp fragments."""
    static_assert(runs > 0 and tiles > 0 and side >= 2 and 16 % side == 0, "expected whole blocks per run")
    p, q = triangle(T.i64(block.index().x), tiles)
    i, j = p * 16, q * 16
    lane = T.i64(block.thread_rank())
    n = out.shape[0]
    group = min((i if lane < 16 else j) + lane % 16, n - 1) // side
    blocks = 16 // side
    begin = group * (runs * blocks)
    aligned = T.i64(x.indptr[group]) == begin and T.i64(x.indptr[group + 1]) == begin + runs * blocks
    sums = [T.f32(0) for _ in range(8)]
    valid = warp.all(aligned)
    panel = (x.values, n, side, 16 * runs)
    if valid:
        sums, valid = _inline_runs(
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
        )
    _complete(x, out, i, j, lane, sums, valid, native, panel, _blocked_value, runs)


@kernel
def gram_rows[F: T.fp](
    x: PackedRows[F],
    out: Matrix[T.f32],
    tiles: int,
    runs: int,
    product: Kernel[..., tuple[T.f32, T.f32, T.f32, T.f32]],
    native: bool,
    region: int,
) -> None:
    """Share validation of contiguous row spans across a square of warp products."""
    static_assert(region == 2 or region == 4, "expected two or four row groups")
    static_assert(runs > 0 and runs <= 2 and tiles > 0, "positive tiles and runs")
    p, q = triangle(T.i64(block.index().x), tiles)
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
    sums = [T.f32(0) for _ in range(8)]
    last = T.i64(-1)
    for band in [s for s in range(runs)]:
        left, _ = x.locate(i, min(i, n - 1) * width + band * 16)
        right, _ = x.locate(j, min(j, n - 1) * width + band * 16)
        valid = valid and min(left, right) > last
        last = max(left, right)
        if left == right:
            if native:
                sums = transposed_tile(panel, i, j, lane, band * 16, band * 16, sums, product, _blocked_pair)
            else:
                sums = _full_tile(panel, i, j, lane, band * 16, band * 16, sums, _blocked_value)
    _complete(x, out, i, j, lane, sums, valid, native, panel, _blocked_value, runs)
