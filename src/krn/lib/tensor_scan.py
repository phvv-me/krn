"""The host scans of a device tensor: `softmax`, `cumsum` and `cumprod` over one axis, each in a new device tensor of
its shape. `cumsum` also takes `exclusive`, `reverse` and `where` options, each a scan of its own kernel.

Each op is a library kernel over the middle axis of a rank-3 view (outer, n, inner), as in tensor_reduce: a block owns
one outer row and 64 inner columns, and the host moves the scanned axis to the middle with a transpose, so no bytes
move. Ragged extents need no masking: a tile reduction skips invalid lanes and a store leaves them alone.

A softmax takes three passes over its line: the peak, folded in the working type since the GPU refuses a float16 max;
the sum of e^(x - peak) in the working type; and the normalized write. A line along the last axis of a matrix is a row
instead, cut into chunks a block each: one launch keeps each chunk's online peak and its sum scaled to it, a second
joins a row's chunks and writes, so two reads and one write, with every lane of a block on the row.

A cumsum carries each line in the working type, and one cast converts the partial back to the operand's type. The
working type is f32 for a float of at most 32 bits and the operand's type otherwise, so an integer wraps in its own
type. A cumsum along a row (the last axis of a matrix or a vector) is a block scan instead: one block a chunk of a row,
each lane scanning 4 neighboring values, a block inclusive scan joining the lanes, and the block's total carried into
the next step. Rows too few to fill the device are cut into chunks; a first launch keeps each chunk's sum, so each chunk
starts from the sum of the chunks before it.
"""

from collections.abc import Callable

from .. import Blocks, Const, Matrix, Tensor, Tiles, block, cg, kernel, math, pipelined, struct, zeros
from .. import types as T
from ..compiler.dtypes import F32, Dtype, from_sketch, to_sketch
from ..runtime.factories import empty
from ..types.numbers.floating import fp
from ..types.numbers.integer import u1
from ..types.numbers.scalar import Ordered

ROW_LANES = 512  # the lanes of a block of the row softmax
SCAN_STEP = 4  # the values each lane of a row scan sums on its own before the block joins the lanes
SCAN_WIDEST = 1024  # the most lanes of a row scan's block, for 4-byte values; half that for narrower ones
ROW_BLOCKS = 2048  # the blocks the row softmax aims at, over all rows: several a multiprocessor on any GPU


@kernel
def peak_middle[E: T.Scalar, A: fp](x: Tensor[E, T.L[3]], peak: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = x[b, 0:1, cols].to(peak.dtype)
    for r in pipelined(x.shape[1], 64):
        total = math.max(total, x[b, r, cols].to(peak.dtype).max(axis=0, keepdims=True))
    peak[b, 0:1, cols] = total


@kernel
def sum_exp_middle[E: T.Scalar, A: fp](x: Tensor[E, T.L[3]], peak: Tensor[A, T.L[3]], total: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    top = peak[b, 0:1, cols]
    acc = zeros(total.dtype, 1, 64)
    for r in pipelined(x.shape[1], 64):
        acc += (x[b, r, cols].to(total.dtype) - top).exp().sum(axis=0, keepdims=True, D=total.dtype)
    total[b, 0:1, cols] = acc


@kernel
def softmax_middle[E: T.Scalar, A: fp](
    x: Tensor[E, T.L[3]],
    peak: Tensor[A, T.L[3]],
    total: Tensor[A, T.L[3]],
    out: Tensor[E, T.L[3]],
) -> None:
    b, cols = block.index().y, block.tile(64)
    top = peak[b, 0:1, cols]
    norm = total[b, 0:1, cols]
    for r in pipelined(x.shape[1], 64):
        out[b, r, cols] = ((x[b, r, cols].to(total.dtype) - top).exp() / norm).to(out.dtype)


@kernel
def peak_chunks[E: T.Scalar](x: Matrix[E], parts: Matrix[T.f32], chunk: Const[int], lanes: Const[int]) -> None:
    group = cg.this_thread_block()
    r, part, lane = block.index().y, block.index().x, block.thread_rank()
    peak, total = -math.inf, 0.0
    for c in range(part * chunk + lane, min((part + 1) * chunk, x.shape[1]), lanes):
        value = x[r, c].to(T.f32)
        new = max(peak, value)
        total = total * math.exp(peak - new, method="precise") + math.exp(value - new, method="precise")
        peak = new
    top = group.reduce(peak, cg.greater)
    total = group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    if lane == 0:
        parts[r, 2 * part] = top
        parts[r, 2 * part + 1] = total


@kernel
def softmax_chunks[E: T.Scalar](
    x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], chunk: Const[int], lanes: Const[int]
) -> None:
    group = cg.this_thread_block()
    r, part, lane = block.index().y, block.index().x, block.thread_rank()
    peak, total = -math.inf, 0.0
    for p in range(lane, parts.shape[1] // 2, lanes):
        new = max(peak, parts[r, 2 * p])
        total = total * math.exp(peak - new, method="precise") + parts[r, 2 * p + 1] * math.exp(
            parts[r, 2 * p] - new, method="precise"
        )
        peak = new
    top = group.reduce(peak, cg.greater)
    scale = 1.0 / group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    for c in range(part * chunk + lane, min((part + 1) * chunk, x.shape[1]), lanes):
        y[r, c] = math.exp(x[r, c].to(T.f32) - top, method="precise") * scale


@kernel
def cumsum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for r in pipelined(x.shape[1], 1):
        carry += x[b, r, cols].to(out.dtype)
        out[b, r, cols] = carry


@kernel
def cumprod_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64) + 1
    for r in pipelined(x.shape[1], 1):
        carry *= x[b, r, cols].to(out.dtype)
        out[b, r, cols] = carry


@kernel
def exclusive_cumsum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for r in pipelined(x.shape[1], 1):
        out[b, r, cols] = carry
        carry += x[b, r, cols].to(out.dtype)


@kernel
def reverse_cumsum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for k in range(x.shape[1]):
        j = x.shape[1] - 1 - k
        carry += x[b, j : j + 1, cols].to(out.dtype)
        out[b, j : j + 1, cols] = carry


@kernel
def masked_cumsum_middle[E: T.Scalar, A: T.Scalar](
    x: Tensor[E, T.L[3]], keep: Tensor[u1, T.L[3]], out: Tensor[A, T.L[3]]
) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for r in pipelined(x.shape[1], 1):
        carry += math.where(keep[b, r, cols], x[b, r, cols].to(out.dtype), 0)
        out[b, r, cols] = carry


@struct
class Scan:
    """The chunks of a row scan: the values of a chunk, a whole number of steps, and the lanes of its block."""

    chunk: Const[int]
    lanes: Const[int]


@kernel
def scan_chunk_sums[E: T.Scalar, A: Ordered](x: Matrix[E], parts: Matrix[A], scan: Scan, acc: type[A]) -> None:
    group = cg.this_thread_block()
    row, part, lane = block.index().x, block.index().y, block.thread_rank()
    total = acc(0)
    for c in range(part * scan.chunk + lane, min((part + 1) * scan.chunk, x.shape[1]), scan.lanes):
        total += x[row, c].to(acc)
    total = group.reduce(total, cg.plus)
    if lane == 0:
        parts[row, part] = total


@kernel
def scan_rows[E: T.Scalar, D: T.Scalar, A: Ordered](
    x: Matrix[E], parts: Matrix[A], out: Matrix[D], scan: Scan, acc: type[A]
) -> None:
    group = cg.this_thread_block()
    row, part, lane = block.index().x, block.index().y, block.thread_rank()
    carry = acc(0)
    for p in range(lane, part, scan.lanes):  # the sums of the chunks before this one
        carry += parts[row, p]
    carry = group.reduce(carry, cg.plus)
    for start in range(part * scan.chunk, min((part + 1) * scan.chunk, x.shape[1]), scan.lanes * SCAN_STEP):
        position = row, start + lane * SCAN_STEP
        total: A = _lane_total(x, position, acc)
        _lane_write(x, out, position, carry + group.inclusive_scan(total, cg.plus) - total, acc)
        carry += group.reduce(total, cg.plus)


@kernel
def _lane_total[A: Ordered](x, position, acc: type[A]) -> A:
    """The sum of a lane's values from `position`, in the accumulator.

    A chunk is whole steps, so only a row's end cuts a lane's values."""
    row, i = position
    total = acc(0)
    for k in range(SCAN_STEP):
        if i + k < x.shape[1]:
            total += x[row, i + k].to(acc)
    return total


@kernel
def _lane_write[A: Ordered](x, out, position, before: A, acc: type[A]) -> None:
    """A lane's running sums from `position`, each `before` plus the values up to it."""
    row, i = position
    running = before
    for k in range(SCAN_STEP):
        if i + k < x.shape[1]:
            running += x[row, i + k].to(acc)
            out[row, i + k] = running


@kernel
def cast_scan[A: T.Scalar, E: T.Scalar](partial: Tensor[A, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    for r in pipelined(out.shape[1], 64):
        out[b, r, cols] = partial[b, r, cols].to(out.dtype)


def softmax[E: T.Scalar](source: Tensor[E], axis: int) -> Tensor[E]:
    """The softmax of a device float tensor over `axis`, in a new device tensor of its shape and type.

    A line along another axis takes three passes over the middle axis of its rank-3 view: the peak, the sum of
    exponentials and the write."""
    if not (element := from_sketch(source.dtype)).is_float:
        raise TypeError(f"softmax takes a float tensor, and this tensor is {element}")
    if len(source.shape) == 2 and axis in (1, -1):  # a line along the last axis of a matrix is a row
        return _softmax_rows(source)
    x, order, launch = _scanned(source, axis)
    work, line = to_sketch(_working(element)), (x.shape[0], 1, x.shape[2])
    peak, total = (empty(line, dtype=work, device=source.device) for _ in range(2))
    out = empty(tuple(source.shape[a] for a in order), dtype=source.dtype, device=source.device)
    peak_middle(x, peak, launch=launch)
    sum_exp_middle(x, peak, total, launch=launch)
    softmax_middle(x, peak, total, out._reshape(x.shape), launch=launch)
    return _unpermute(out, order)


def _softmax_rows(rows: Tensor) -> Tensor:
    """The softmax of each row of the matrix `rows`, its rows cut into chunks of one block each."""
    outer, n = rows.shape
    chunks = max(1, min(ROW_BLOCKS // outer, n // ROW_LANES))
    chunk = -(-n // chunks)
    parts = empty((outer, 2 * chunks), dtype=T.f32, device=rows.device)
    out = empty(rows.shape, dtype=rows.dtype, device=rows.device)
    launch = Blocks(chunks, outer, threads=ROW_LANES)
    peak_chunks(rows, parts, chunk, ROW_LANES, launch=launch)
    softmax_chunks(rows, parts, out, chunk, ROW_LANES, launch=launch)
    return out


def row_cumsum[R: T.Scalar](source: Tensor, result: type[R]) -> Tensor[R]:
    """The cumsum of each row of a matrix, or of a vector as one row, in `result`.

    It is the block scan of `scan_rows`."""
    rows = source if len(source.shape) == 2 else source.reshape(1, source.shape[0])
    outer, n = rows.shape
    acc, (scan, chunks) = (
        to_sketch(_working(from_sketch(source.dtype))),
        _scan_plan(outer, n, from_sketch(source.dtype)),
    )
    parts = empty((outer, chunks), dtype=acc, device=source.device)
    out = empty((outer, n), dtype=result, device=source.device)
    launch = Blocks(outer, chunks, threads=scan.lanes)  # rows on x, which takes the most blocks
    if chunks > 1:
        scan_chunk_sums(rows, parts, scan, acc=acc, launch=launch)
    scan_rows(rows, parts, out, scan, acc=acc, launch=launch)
    return out if len(source.shape) == 2 else out.reshape(*source.shape)


def _scan_plan(outer: int, n: int, element: Dtype) -> tuple[Scan, int]:
    """The chunks of `outer` rows of `n` values: their lanes and values, and how many a row is cut into."""
    # the faster of 1024 and 512 lanes on the RTX 4090 (L1_089's written kernel), and no more than a row needs for 4
    # values a lane, at least a warp, so a short row leaves no lane idle
    widest = SCAN_WIDEST if element.bits >= 32 else SCAN_WIDEST // 2
    lanes = min(widest, max(32, 1 << (-(-n // SCAN_STEP) - 1).bit_length()))
    span = lanes * SCAN_STEP
    chunks = max(1, min(ROW_BLOCKS // outer, n // span))
    chunk = -(-n // (chunks * span)) * span  # whole steps, so no lane's 4 values cross into the next chunk
    return Scan(chunk=chunk, lanes=lanes), max(1, -(-n // chunk))


def running(
    source: Tensor, axis: int, scan: Callable[..., None], result: type[T.Scalar], keep: Tensor | None = None
) -> Tensor:
    """`scan` over the rank-3 view of `source` along `axis`, then one cast to `result`.

    The scan folds in the working type. A `keep` mask is read through the same view, so its elements line up with the
    scanned ones."""
    x, order, launch = _scanned(source, axis)
    shape, work = tuple(source.shape[a] for a in order), _working(from_sketch(source.dtype))
    partial = empty(shape, dtype=to_sketch(work), device=source.device)
    operands = (x,) if keep is None else (x, keep.transpose(*order)._reshape(x.shape))
    scan(*operands, partial._reshape(x.shape), launch=launch)
    if work == from_sketch(result):
        return _unpermute(partial, order)
    out = empty(shape, dtype=result, device=source.device)
    cast_scan(partial._reshape(x.shape), out._reshape(x.shape), launch=launch)
    return _unpermute(out, order)


def _working(element: Dtype) -> Dtype:
    """The type a scan folds in: f32 for a float of at most 32 bits, the operand's type otherwise."""
    return F32 if element.is_float and element.bits <= 32 else element


def _scanned(source: Tensor, axis: int) -> tuple[Tensor, tuple[int, ...], Tiles]:
    """`source` as a rank-3 (outer, n, inner) view with `axis` in the middle.

    It comes with the axis order that put it there and the launch of one block per outer row and 64 inner columns."""
    rank = len(source.shape)
    if not 1 <= rank <= 3:
        raise TypeError(f"scan takes a tensor of rank 1 to 3, and this tensor has rank {rank}")
    if not -rank <= axis < rank:
        raise IndexError(f"axis {axis} is out of range for a tensor of rank {rank}")
    axis %= rank
    kept = [a for a in range(rank) if a != axis]
    order = (*kept[:1], axis, *kept[1:])
    view = source.transpose(*order)
    lifted = {1: (1, *view.shape, 1), 2: (*view.shape, 1), 3: view.shape}[rank]
    outer, _, inner = lifted
    return view._reshape(lifted), order, Tiles((outer, inner), (1, 64))


def _unpermute(result: Tensor, order: tuple[int, ...]) -> Tensor:
    """`result` with its axes back in the source's order: a transpose view, so no bytes move."""
    return result.transpose(*(order.index(a) for a in range(len(order))))
