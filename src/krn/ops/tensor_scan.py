from collections.abc import Mapping
from functools import partial

from .. import Blocks, Matrix, Tensor, block, cg, kernel, math, struct
from .. import types as T
from .._internals.il.row_walk import RowWalk
from ..compiler.dtypes import folded, from_sketch, to_sketch
from ..facts.targets import NV, Apple, Target
from ..lang.apple import mpsgraph
from ..lang.nv import cccl
from ..runtime.factories import empty
from ..types.numbers.floating import fp
from ..types.numbers.scalar import Ordered
from .candidates import Declined
from .general import General, mode_pin
from .routes import Work, tensor_seconds
from .tiles import grid_limits, spans

SCAN_STEP = 4
SCAN_WIDEST = 128
SCAN_CHUNK = 8
SCAN_FEWEST = 4
LOWEST = -3.4028234663852886e38


@kernel
def peak_chunks[E: T.Scalar](
    x: Matrix[E],
    parts: Matrix[T.f32],
    scale: T.f32,
    chunk: int,
    lanes: int,
    base: T.u32,
    period: T.u32,
    first: T.i32,
    lower=False,
) -> None:
    """The peak of each chunk of each row of `x * scale` and the sum of its exponentials under that peak.

    A block along x is a chunk, along y a row and along z a run of `period` rows, from row `base` on. With `lower` a
    row reads its columns up to `first` plus its place in its run, as `softmax_rows` describes."""
    group = cg.this_thread_block()
    part, lane = block.index().x, block.thread_rank()
    row = base + block.index().z * period + block.index().y
    end = min((part + 1) * chunk, x.shape[1])
    if lower:
        end = min(end, first + block.index().y + 1)
    peak, total = LOWEST, 0.0
    for c in range(part * chunk + lane, end, lanes):
        peak, total = _risen(peak, total, x[row, c].to(T.f32) * scale)
    top = group.reduce(peak, cg.greater)
    total = group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    if lane == 0:
        parts[row, 2 * part] = top
        parts[row, 2 * part + 1] = total


@kernel
def _risen(peak: T.f32, total: T.f32, value: T.f32) -> tuple[T.f32, T.f32]:
    """An online peak and the sum of the exponentials under it, with `value` joined."""
    new = max(peak, value)
    return new, total * math.exp(peak - new, method="precise") + math.exp(value - new, method="precise")


@kernel
def _weighed[F: fp, I: T.Integer](y: Matrix[F], low: Matrix[F], row: T.u32, c: I, weight: T.f32, split: bool) -> T.f32:
    """Write `weight` at `y[row, c]`, and with `split` what its rounding left into `low`."""
    if split:
        rounded = weight.to(y.dtype)
        y[row, c] = rounded
        low[row, c] = weight - rounded.to(T.f32)
    else:
        y[row, c] = weight
    return weight


@kernel
def softmax_whole[E: T.Scalar, D: T.Scalar, R: T.Scalar](
    x: Matrix[E],
    y: Matrix[D],
    low: Matrix[R],
    scale: T.f32,
    lanes: int,
    base: T.u32,
    period: T.u32,
    first: T.u32,
    split=False,
    lower=False,
) -> None:
    """The softmax of `x * scale` into `y` in one launch, a block a row: `peak_chunks`'s grid of one chunk.

    A block reads its row twice, for the peak and the sum under it and for the weights, and the second read finds the
    row where the first left it. Two launches, each reading every row, took 1.5 to 3.9 times as long on sm_86, sm_89,
    sm_110a and sm_120a to 4,000 keys a row and 1.1 to 1.5 times at 10,000 (16,000 rows of 1,000 float32 scores on
    sm_120a: 304 us against 187; December 12). `split` and `lower` are `softmax_chunks`'s."""
    group = cg.this_thread_block()
    lane = block.thread_rank()
    row = base + block.index().z * period + block.index().y
    seen = min(x.shape[1], block.index().y + first + 1) if lower else x.shape[1]
    peak, total = LOWEST, 0.0
    for c in range(lane, seen, lanes):
        peak, total = _risen(peak, total, x[row, c].to(T.f32) * scale)
    top = group.reduce(peak, cg.greater)
    inverse = 1.0 / group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    for c in range(lane, x.shape[1], lanes):
        score = x[row, c].to(T.f32) * scale
        if lower:
            score = math.where(c < seen, score, LOWEST)
        _weighed(y, low, row, c, math.exp(score - top, method="precise") * inverse, split)


@kernel
def softmax_chunks[E: T.Scalar, D: T.Scalar, R: T.Scalar](
    x: Matrix[E],
    parts: Matrix[T.f32],
    y: Matrix[D],
    low: Matrix[R],
    scale: T.f32,
    chunk: int,
    lanes: int,
    base: T.u32,
    period: T.u32,
    first: T.i32,
    split=False,
    lower=False,
) -> None:
    """The softmax of `x * scale` into `y`, on the grid of `peak_chunks`.

    With `split` its remainder after rounding to `y`'s type goes into `low`, which it leaves untouched otherwise.
    With `lower` a row reads its columns up to `first` plus its place in its run, and the rest weigh 0."""
    group = cg.this_thread_block()
    part, lane = block.index().x, block.thread_rank()
    row = base + block.index().z * period + block.index().y
    end = min((part + 1) * chunk, x.shape[1])
    seen = end
    if lower:
        seen = min(end, first + block.index().y + 1)
    peak, total = LOWEST, 0.0
    for p in range(lane, parts.shape[1] // 2, lanes):
        new = max(peak, parts[row, 2 * p])
        total = total * math.exp(peak - new, method="precise") + parts[row, 2 * p + 1] * math.exp(
            parts[row, 2 * p] - new, method="precise"
        )
        peak = new
    top = group.reduce(peak, cg.greater)
    inverse = 1.0 / group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    for c in range(part * chunk + lane, end, lanes):
        score = x[row, c].to(T.f32) * scale
        if lower:
            score = math.where(c < seen, score, LOWEST)
        _weighed(y, low, row, c, math.exp(score - top, method="precise") * inverse, split)


@struct
class Scan:
    """A row scan: the values of a chunk (a whole number of steps), the lanes of its block, and its options. It
    multiplies or adds, keeps for each element the fold of those before it, runs from the right, and reads a mask
    that drops elements."""

    chunk: int
    lanes: int
    product: bool = False
    exclusive: bool = False
    reverse: bool = False
    masked: bool = False


@kernel
def _taken[E: T.Scalar, K: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], row: T.u32 | int, c: T.u32, scan: Scan, acc: type[A]
) -> A:
    """The value the scan folds at position `c` of its order: the row read from the right when the scan runs from
    there, and zero where the mask drops the element."""
    at = c
    if scan.reverse:
        at = x.shape[1] - 1 - c
    value = x[row, at].to(acc)
    if scan.masked:
        value = math.where(T.u1(keep[row, at]), value, acc(0))
    return value


@kernel
def _joined[A: Ordered](a: A, b: A, scan: Scan) -> A:
    """`a` and `b` multiplied or added, as the scan folds."""
    return a * b if scan.product else a + b


@kernel
def _met[A: Ordered](total: A, scan: Scan) -> A:
    """`total` folded over the threads of the block."""
    if scan.product:
        return cg.this_thread_block().reduce(total, cg.times)
    return cg.this_thread_block().reduce(total, cg.plus)


@kernel
def _identity[A: Ordered](scan: Scan, acc: type[A]) -> A:
    """What the scan's fold starts from."""
    return acc(1) if scan.product else acc(0)


@kernel
def scan_chunk_folds[E: T.Scalar, K: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], parts: Matrix[A], scan: Scan, acc: type[A]
) -> None:
    """The fold of each chunk of each row, one block a chunk."""
    row, part, lane = block.index().x, block.index().y, block.thread_rank()
    total = _identity(scan, acc)
    for c in range(part * scan.chunk + lane, min((part + 1) * scan.chunk, x.shape[1]), scan.lanes):
        total = _joined(total, _taken(x, keep, row, c, scan, acc), scan)
    total = _met(total, scan)
    if lane == 0:
        parts[row, part] = total


@kernel
def scan_rows[E: T.Scalar, K: T.Scalar, D: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], parts: Matrix[A], out: Matrix[D], scan: Scan, acc: type[A]
) -> None:
    """The scan of each chunk, one block a chunk: the fold of the chunks before it, then each lane's step of values
    after the lanes before it."""
    row, part, lane = block.index().x, block.index().y, block.thread_rank()
    carry = _identity(scan, acc)
    for p in range(lane, part, scan.lanes):
        carry = _joined(carry, parts[row, p], scan)
    _scan_chunk(x, keep, out, _met(carry, scan), scan, acc)


@kernel
def scan_whole_rows[E: T.Scalar, K: T.Scalar, D: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], out: Matrix[D], scan: Scan, acc: type[A]
) -> None:
    """The scan of each row whole, one block a row, with no folds of chunks to read."""
    _scan_chunk(x, keep, out, _identity(scan, acc), scan, acc)


@kernel
def _scan_chunk[E: T.Scalar, K: T.Scalar, O: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], out: Matrix[O], carry: A, scan: Scan, acc: type[A]
) -> None:
    """Scan the block's chunk of its row after `carry`, the fold of the values before it.

    Each lane takes its step of values after the lanes before it."""
    group = cg.this_thread_block()
    row, part, lane = block.index().x, block.index().y, block.thread_rank()
    for start in range(part * scan.chunk, min((part + 1) * scan.chunk, x.shape[1]), scan.lanes * SCAN_STEP):
        i = start + lane * SCAN_STEP
        four = _four(x, keep, row, i, scan, acc)
        total = _folded(four, scan)
        if scan.product:
            before = carry * group.exclusive_scan(total, cg.times, acc(1))
        else:
            before = carry + group.inclusive_scan(total, cg.plus) - total
        _write_four(out, row, i, before, four, scan)
        carry = _joined(carry, _met(total, scan), scan)


@kernel
def _four[E: T.Scalar, K: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], row: T.u32 | int, c: T.u32, scan: Scan, acc: type[A]
) -> tuple[A, A, A, A]:
    """The four values from position `c` of the scan's order, read once: a lane keeps its step in registers."""
    return (
        _held(x, keep, row, c, scan, acc),
        _held(x, keep, row, c + 1, scan, acc),
        _held(x, keep, row, c + 2, scan, acc),
        _held(x, keep, row, c + 3, scan, acc),
    )


@kernel
def _folded[A: Ordered](four: tuple[A, A, A, A], scan: Scan) -> A:
    """The fold of four values in order."""
    first, second, third, fourth = four
    return _joined(_joined(_joined(first, second, scan), third, scan), fourth, scan)


@kernel
def _write_four[O: T.Scalar, A: Ordered](
    out: Matrix[O], row: T.u32 | int, c: T.u32, running: A, four: tuple[A, A, A, A], scan: Scan
) -> A:
    """Write the running folds of four values from position `c`, and return the fold after them."""
    first, second, third, fourth = four
    running = _written(out, row, c, running, first, scan)
    running = _written(out, row, c + 1, running, second, scan)
    running = _written(out, row, c + 2, running, third, scan)
    return _written(out, row, c + 3, running, fourth, scan)


@kernel
def _held[E: T.Scalar, K: T.Scalar, A: Ordered](
    x: Matrix[E], keep: Matrix[K], row: T.u32 | int, c: T.u32, scan: Scan, acc: type[A]
) -> A:
    """The value the scan folds at position `c` of its order, read once and kept by its lane for its step of
    `SCAN_STEP`; what the fold starts from past the end of the row."""
    value = _identity(scan, acc)
    if c < x.shape[1]:
        value = _taken(x, keep, row, c, scan, acc)
    return value


@kernel
def _written[O: T.Scalar, A: Ordered](
    out: Matrix[O], row: T.u32 | int, c: T.u32, running: A, value: A, scan: Scan
) -> A:
    """Write the running fold at position `c` of the scan's order, `running` with `value` joined, or `running` alone
    for an exclusive scan, and return the fold after it."""
    after = _joined(running, value, scan)
    if c < out.shape[1]:
        at = c
        if scan.reverse:
            at = out.shape[1] - 1 - c
        if scan.exclusive:
            out[row, at] = running
        else:
            out[row, at] = after
    return after


def softmax_rows(
    rows: Tensor, out: Tensor, low: Tensor | None = None, scale: float = 1.0, lower: tuple[int, int] | None = None
) -> None:
    """The softmax of each row of the matrix `rows` times `scale` into `out`, a block a chunk of a row.

    A row that is one chunk takes one launch (`softmax_whole`); a row cut into more takes one for the chunks' peaks
    and sums and one for the weights. With `low` each weight is the sum of two values of `out`'s type, the rounded
    weight in `out` and its remainder in `low`. With `lower`, a period and a first row, row `r` reads its columns up
    to `first + r % period` and the rest weigh 0: the rows from `first` on of stacked lower triangles of `period` rows
    each, which a causal attention's scores are. A period fits the y axis of the device's grid, since a launch runs
    whole triangles and so divides no row index: a kernel that divides can fail, and a launch of one cost an RTX
    4090's host 6.2 us against 4.0 (December 11)."""
    outer, n = rows.shape
    device = rows.device
    written = from_sketch(out.dtype).bits * (1 if low is None else 2)
    moved = n * (2 * from_sketch(rows.dtype).bits + written) // 8
    walk = RowWalk(moved=moved, computed=5 * n, added=1, again=True, scans=True)
    lanes, chunks = walk.cut(device.target, outer, n)
    chunk = -(-n // chunks)
    split, remainder = low is not None, rows if low is None else low
    period, first = lower or (0, 0)
    _, tall, deep = grid_limits(device.adapter.limits.max_grid)
    if lower is None:
        grids = [(base, Blocks(chunks, count, threads=lanes)) for base, count in spans(outer, tall)]
    else:
        runs = spans(outer // period, deep)
        grids = [(run * period, Blocks(chunks, period, count, threads=lanes)) for run, count in runs]
    if chunks == 1:
        for base, launch in grids:
            softmax_whole(
                rows,
                out,
                remainder,
                scale,
                lanes,
                base,
                period,
                first,
                split=split,
                lower=lower is not None,
                launch=launch,
            )
        return
    parts = empty((outer, 2 * chunks), dtype=T.f32, device=device)
    for base, launch in grids:
        peak_chunks(rows, parts, scale, chunk, lanes, base, period, first, lower=lower is not None, launch=launch)
    for base, launch in grids:
        softmax_chunks(
            rows,
            parts,
            out,
            remainder,
            scale,
            chunk,
            lanes,
            base,
            period,
            first,
            split=split,
            lower=lower is not None,
            launch=launch,
        )


def row_scan[R: T.Scalar](
    source: Tensor,
    result: type[R],
    *,
    product: bool = False,
    exclusive: bool = False,
    reverse: bool = False,
    keep: Tensor | None = None,
) -> Tensor[R]:
    """The scan of each row of a matrix, or of a vector as one row, in `result`: a running sum, or a running product,
    with the options of `Scan`; `keep` is the mask of the elements a masked sum reads. A vector and its scan are viewed
    as one row for the launches alone, which a held call's replay does not make."""
    rows = source if len(source.shape) == 2 else source.reshape(1, source.shape[0])
    outer, n = rows.shape
    acc, (plan, chunks) = (
        to_sketch(folded(from_sketch(source.dtype))[0]),
        _scan_plan(outer, n, source.device.target),
    )
    scan = Scan(
        chunk=plan.chunk,
        lanes=plan.lanes,
        product=product,
        exclusive=exclusive,
        reverse=reverse,
        masked=keep is not None,
    )
    whole = empty(source.shape, dtype=result, device=source.device)
    out = whole if len(source.shape) == 2 else whole._reshape(rows.shape)
    held = rows if keep is None else keep._reshape(rows.shape)
    launch = Blocks(outer, chunks, threads=scan.lanes)
    if chunks == 1:
        scan_whole_rows(rows, held, out, scan, acc=acc, launch=launch)
    else:
        parts = empty((outer, chunks), dtype=acc, device=source.device)
        scan_chunk_folds(rows, held, parts, scan, acc=acc, launch=launch)
        scan_rows(rows, held, parts, out, scan, acc=acc, launch=launch)
    return whole


def _scan_costs(source: Tensor, product: bool, exclusive: bool, reverse: bool) -> Mapping[str, float]:
    """The seconds of each measured body of a scan."""
    return tensor_seconds(source, "scanned", Work.lines(source))


@partial(General, costs=_scan_costs, pin=mode_pin)
def scanned(source: Tensor, product: bool, exclusive: bool, reverse: bool) -> Tensor:
    """The running sum, or product, of each row of `source` in its own type, or in int32 for flags.

    `dispatch.mode` pins a vendor's body."""
    result = to_sketch(folded(from_sketch(source.dtype))[1])
    return row_scan(source, result, product=product, exclusive=exclusive, reverse=reverse)


@scanned.on(Apple, library=True)
def mpsgraph_scan(source: Tensor, product: bool, exclusive: bool, reverse: bool) -> Tensor:
    """MPSGraph's cumulative sum or product over the tensor's buffer."""
    if not mpsgraph.takes(source):
        raise Declined("MPSGraph reads dense float32 or float16 tensors at the start of their buffers")
    out = empty(source.shape, dtype=source.dtype, device=source.device)
    axis, stream = len(source.shape) - 1, source.device.launch_stream()
    mpsgraph.scan(source, out, axis, stream, product=product, exclusive=exclusive, reverse=reverse)
    return out


@scanned.on(NV, library=True)
def cccl_scan(source: Tensor, product: bool, exclusive: bool, reverse: bool) -> Tensor:
    """The device scan of CUDA-Python's parallel algorithms, one pass over a vector."""
    if len(source.shape) != 1 or product or reverse or not cccl.takes(source):
        raise Declined("the device scan sums a dense vector forward, in a type whose sum folds in the type itself")
    out = source.device._empty(source.dtype, source.shape[0])
    cccl.cumsum(source, out, source.device.launch_stream(), exclusive=exclusive)
    return out


def _scan_plan(outer: int, n: int, target: Target) -> tuple[Scan, int]:
    """The chunks of `outer` rows of `n` values on `target`: their lanes, values and count a row.

    A chunk spans what a GPU block's lanes take a step whatever the lanes that walk it: spans of one lane cut a row of
    100 into 13 chunks on a CPU, two launches where one did, and took an exclusive cumsum of 100 rows of 100 on Grace
    from 100 to 150 µs. A row is cut only while the rows leave blocks free and into chunks of `SCAN_CHUNK` steps or
    more: a block walks its row a step after a step, which a long row pays for when few rows run (one row of 100,000
    takes 118 µs whole and 5 cut on a Hopper), and rows that fill the device are faster whole, in one launch (1,000
    rows of 10,000 take 128 µs whole and 177 cut)."""
    most = min(SCAN_WIDEST, max(32, 1 << (-(-n // SCAN_STEP) - 1).bit_length()))
    span = most * SCAN_STEP
    chunks = min(target.held(most) // outer, n // (SCAN_CHUNK * span))
    if chunks < SCAN_FEWEST:
        chunks = 1
    chunk = -(-n // (chunks * span)) * span
    return Scan(chunk=chunk, lanes=target.block_lanes(most)), max(1, -(-n // chunk))
