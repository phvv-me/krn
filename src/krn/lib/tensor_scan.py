from collections.abc import Callable
from functools import partial

from .. import Blocks, Matrix, Tensor, Tiles, block, cg, kernel, math, pipelined, struct, zeros
from .. import types as T
from ..compiler.dtypes import F32, Dtype, from_sketch, to_sketch
from ..facts.targets import NV, Apple, Target
from ..lang.apple import mpsgraph
from ..lang.nv import cccl
from ..runtime.factories import empty
from ..types.numbers.floating import fp
from ..types.numbers.integer import u1
from ..types.numbers.scalar import Ordered
from .candidates import Declined
from .general import General, mode_pin
from .tensor_reduce import axis_index

ROW_LANES = 512  # the threads of a block of a GPU (`Target.block_lanes`)
SCAN_STEP = 4  # the values a lane keeps in registers a step, which `_four` reads once (8 measured slower)
SCAN_WIDEST = 128  # the lanes of a scan's block at most (10,000 rows of 10,000 took 2.3 times as long with 1,024)
SCAN_CHUNK = 8  # the steps of a block a chunk of a cut row holds at least
SCAN_FEWEST = 4  # the chunks a row is cut into at least: fewer do not pay for the launch that folds them
ROW_BLOCKS = 2048
LOWEST = -3.4028234663852886e38  # an online peak starts here, not at -inf, or a lane of only -inf finds -inf - -inf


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
def peak_chunks[E: T.Scalar](x: Matrix[E], parts: Matrix[T.f32], scale: T.f32, chunk: int, lanes: int) -> None:
    group = cg.this_thread_block()
    r, part, lane = block.index().y, block.index().x, block.thread_rank()
    peak, total = LOWEST, 0.0
    for c in range(part * chunk + lane, min((part + 1) * chunk, x.shape[1]), lanes):
        value = x[r, c].to(T.f32) * scale
        new = max(peak, value)
        total = total * math.exp(peak - new, method="precise") + math.exp(value - new, method="precise")
        peak = new
    top = group.reduce(peak, cg.greater)
    total = group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    if lane == 0:
        parts[r, 2 * part] = top
        parts[r, 2 * part + 1] = total


@kernel
def softmax_chunks[E: T.Scalar, D: T.Scalar, R: T.Scalar](
    x: Matrix[E], parts: Matrix[T.f32], y: Matrix[D], low: Matrix[R], scale: T.f32, chunk: int, lanes: int, split=False
) -> None:
    """The softmax of `x * scale` into `y`, and with `split` its remainder after rounding to `y`'s type into `low`,
    which it leaves untouched otherwise."""
    group = cg.this_thread_block()
    r, part, lane = block.index().y, block.index().x, block.thread_rank()
    peak, total = LOWEST, 0.0
    for p in range(lane, parts.shape[1] // 2, lanes):
        new = max(peak, parts[r, 2 * p])
        total = total * math.exp(peak - new, method="precise") + parts[r, 2 * p + 1] * math.exp(
            parts[r, 2 * p] - new, method="precise"
        )
        peak = new
    top = group.reduce(peak, cg.greater)
    inverse = 1.0 / group.reduce(total * math.exp(peak - top, method="precise"), cg.plus)
    for c in range(part * chunk + lane, min((part + 1) * chunk, x.shape[1]), lanes):
        weight = math.exp(x[r, c].to(T.f32) * scale - top, method="precise") * inverse
        if split:
            rounded = weight.to(y.dtype)
            y[r, c] = rounded
            low[r, c] = (weight - rounded.to(T.f32)).to(low.dtype)
        else:
            y[r, c] = weight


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
def _taken[A: Ordered](x, keep, row, c, scan: Scan, acc: type[A]) -> A:
    """The value the scan folds at position `c` of its order: the row read from the right when the scan runs from
    there, and zero where the mask drops the element."""
    at = c
    if scan.reverse:
        at = x.shape[1] - 1 - c
    value = x[row, at].to(acc)
    if scan.masked:
        value = math.where(keep[row, at], value, acc(0))
    return value


@kernel
def _joined(a, b, scan: Scan):
    """`a` and `b` multiplied or added, as the scan folds."""
    return a * b if scan.product else a + b


@kernel
def _met(total, scan: Scan):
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
def _scan_chunk[A: Ordered](x, keep, out, carry, scan: Scan, acc: type[A]):
    """Scan the block's chunk of its row after `carry`, the fold of the values before it.

    Each lane takes its step of values after the lanes before it."""
    group = cg.this_thread_block()
    row, part, lane = block.index().x, block.index().y, block.thread_rank()
    for start in range(part * scan.chunk, min((part + 1) * scan.chunk, x.shape[1]), scan.lanes * SCAN_STEP):
        i = start + lane * SCAN_STEP
        four = _four(x, keep, row, i, scan, acc)
        total = _folded(four, scan)
        if scan.product:
            before = carry * group.exclusive_scan(total, cg.times, 1)
        else:
            before = carry + group.inclusive_scan(total, cg.plus) - total
        _write_four(out, row, i, before, four, scan)
        carry = _joined(carry, _met(total, scan), scan)


@kernel
def _four[A: Ordered](x, keep, row, c, scan: Scan, acc: type[A]):
    """The four values from position `c` of the scan's order, read once: a lane keeps its step in registers."""
    return (
        _held(x, keep, row, c, scan, acc),
        _held(x, keep, row, c + 1, scan, acc),
        _held(x, keep, row, c + 2, scan, acc),
        _held(x, keep, row, c + 3, scan, acc),
    )


@kernel
def _folded(four, scan: Scan):
    """The fold of four values in order."""
    first, second, third, fourth = four
    return _joined(_joined(_joined(first, second, scan), third, scan), fourth, scan)


@kernel
def _write_four(out, row, c, running, four, scan: Scan):
    """Write the running folds of four values from position `c`, and return the fold after them."""
    first, second, third, fourth = four
    running = _written(out, row, c, running, first, scan)
    running = _written(out, row, c + 1, running, second, scan)
    running = _written(out, row, c + 2, running, third, scan)
    return _written(out, row, c + 3, running, fourth, scan)


@kernel
def _held[A: Ordered](x, keep, row, c, scan: Scan, acc: type[A]) -> A:
    """The value the scan folds at position `c` of its order, read once and kept by its lane for its step of
    `SCAN_STEP`; what the fold starts from past the end of the row."""
    value = _identity(scan, acc)
    if c < x.shape[1]:
        value = _taken(x, keep, row, c, scan, acc)
    return value


@kernel
def _written(out, row, c, running, value, scan: Scan):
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


@kernel
def cast_scan[A: T.Scalar, E: T.Scalar](wide: Tensor[A, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    for r in pipelined(out.shape[1], 64):
        out[b, r, cols] = wide[b, r, cols].to(out.dtype)


def softmax[E: T.Scalar](source: Tensor[E], axis: int) -> Tensor[E]:
    """The softmax of a device float tensor over `axis`, in a new device tensor of its shape and type."""
    if not (element := from_sketch(source.dtype)).is_float:
        raise TypeError(f"softmax takes a float tensor, and this tensor is {element}")
    if len(source.shape) == 2 and axis in (1, -1):
        out = empty(source.shape, dtype=source.dtype, device=source.device)
        softmax_rows(source, out)
        return out
    x, order, launch = _scanned(source, axis)
    work, line = to_sketch(_working(element)), (x.shape[0], 1, x.shape[2])
    peak, total = (empty(line, dtype=work, device=source.device) for _ in range(2))
    out = empty(tuple(source.shape[a] for a in order), dtype=source.dtype, device=source.device)
    peak_middle(x, peak, launch=launch)
    sum_exp_middle(x, peak, total, launch=launch)
    softmax_middle(x, peak, total, out._reshape(x.shape), launch=launch)
    return _unpermute(out, order)


def softmax_rows(rows: Tensor, out: Tensor, low: Tensor | None = None, scale: float = 1.0) -> None:
    """The softmax of each row of the matrix `rows` times `scale` into `out`, cut into chunks of one block each. With
    `low` each weight is the sum of two values of `out`'s type, the rounded weight in `out` and its remainder in `low`.

    A chunk is at least a GPU block's lanes long whatever the lanes that walk it: cut by one lane, a row of 10 took 10
    chunks on a CPU."""
    outer, n = rows.shape
    lanes = rows.device.target.block_lanes(ROW_LANES)
    chunks = max(1, min(ROW_BLOCKS // outer, n // ROW_LANES))
    chunk = -(-n // chunks)
    parts = empty((outer, 2 * chunks), dtype=T.f32, device=rows.device)
    launch = Blocks(chunks, outer, threads=lanes)
    peak_chunks(rows, parts, scale, chunk, lanes, launch=launch)
    split, remainder = low is not None, rows if low is None else low  # untouched unsplit: any matrix will do
    softmax_chunks(rows, parts, out, remainder, scale, chunk, lanes, split=split, launch=launch)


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
        to_sketch(_working(from_sketch(source.dtype))),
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
    held = rows if keep is None else keep._reshape(rows.shape)  # an unmasked scan never reads it
    launch = Blocks(outer, chunks, threads=scan.lanes)
    if chunks == 1:
        scan_whole_rows(rows, held, out, scan, acc=acc, launch=launch)
    else:
        parts = empty((outer, chunks), dtype=acc, device=source.device)
        scan_chunk_folds(rows, held, parts, scan, acc=acc, launch=launch)
        scan_rows(rows, held, parts, out, scan, acc=acc, launch=launch)
    return whole


def along_rows(source: Tensor, axis: int) -> bool:
    """Whether `axis` is the last one of a vector or a matrix, whose scan is the row scan."""
    rank = len(source.shape)
    return rank in (1, 2) and axis % rank == rank - 1


def own_scan[R: T.Scalar](
    source: Tensor, axis: int, result: type[R], *, product: bool = False, exclusive: bool = False, reverse: bool = False
) -> Tensor[R]:
    """krn's own unmasked scan along `axis` in `result`: the row scan along the last axis of a vector or a matrix, else
    one kernel an option, so the options are not combined there."""
    if along_rows(source, axis):
        return row_scan(source, result, product=product, exclusive=exclusive, reverse=reverse)
    if product:
        return running(source, axis, cumprod_middle, result)
    if exclusive and reverse:
        raise NotImplementedError(
            "an exclusive reverse cumsum is not built along an axis that is not the last of a matrix or a vector: "
            "take exclusive=True or reverse=True"
        )
    if reverse:
        return running(source, axis, reverse_cumsum_middle, result)
    return running(source, axis, exclusive_cumsum_middle if exclusive else cumsum_middle, result)


@partial(General, pin=mode_pin)
def scanned(source: Tensor, axis: int, product: bool, exclusive: bool, reverse: bool) -> Tensor:
    """The running sum, or product, of `source` along `axis` in its own type: `lib.mode` pins a vendor's body."""
    return own_scan(source, axis, source.dtype, product=product, exclusive=exclusive, reverse=reverse)


@scanned.on(Apple)
def mpsgraph_scan(source: Tensor, axis: int, product: bool, exclusive: bool, reverse: bool) -> Tensor:
    """MPSGraph's cumulative sum or product over the tensor's buffer."""
    if not mpsgraph.takes(source):
        raise Declined("MPSGraph reads dense float32 or float16 tensors at the start of their buffers")
    out = empty(source.shape, dtype=source.dtype, device=source.device)
    stream, along = source.device.launch_stream(), axis % len(source.shape)
    mpsgraph.scan(source, out, along, stream, product=product, exclusive=exclusive, reverse=reverse)
    return out


@scanned.on(NV)
def cccl_scan(source: Tensor, axis: int, product: bool, exclusive: bool, reverse: bool) -> Tensor:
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
    chunks = min(ROW_BLOCKS // outer, n // (SCAN_CHUNK * span))
    if chunks < SCAN_FEWEST:
        chunks = 1
    chunk = -(-n // (chunks * span)) * span
    return Scan(chunk=chunk, lanes=target.block_lanes(most)), max(1, -(-n // chunk))


def running(
    source: Tensor, axis: int, scan: Callable[..., None], result: type[T.Scalar], keep: Tensor | None = None
) -> Tensor:
    """`scan` over the rank-3 view of `source` along `axis`, then one cast to `result`."""
    x, order, launch = _scanned(source, axis)
    shape, work = tuple(source.shape[a] for a in order), _working(from_sketch(source.dtype))
    wide = empty(shape, dtype=to_sketch(work), device=source.device)
    operands = (x,) if keep is None else (x, keep.transpose(*order)._reshape(x.shape))
    scan(*operands, wide._reshape(x.shape), launch=launch)
    if work == from_sketch(result):
        return _unpermute(wide, order)
    out = empty(shape, dtype=result, device=source.device)
    cast_scan(wide._reshape(x.shape), out._reshape(x.shape), launch=launch)
    return _unpermute(out, order)


def _working(element: Dtype) -> Dtype:
    """The type a scan folds in: f32 for a float of at most 32 bits, the operand's type otherwise."""
    return F32 if element.is_float and element.bits <= 32 else element


def _scanned(source: Tensor, axis: int) -> tuple[Tensor, tuple[int, ...], Tiles]:
    """`source` as a rank-3 (outer, n, inner) view with `axis` in the middle."""
    rank = len(source.shape)
    if not 1 <= rank <= 3:
        raise TypeError(f"scan takes a tensor of rank 1 to 3, and this tensor has rank {rank}")
    axis = axis_index(axis, rank)
    kept = [a for a in range(rank) if a != axis]
    order = (*kept[:1], axis, *kept[1:])
    view = source if order == tuple(range(rank)) else source.transpose(*order)
    lifted = {1: (1, *view.shape, 1), 2: (*view.shape, 1), 3: view.shape}[rank]
    outer, _, inner = lifted
    return view._reshape(lifted), order, Tiles((outer, inner), (1, 64))


def _unpermute(result: Tensor, order: tuple[int, ...]) -> Tensor:
    """`result` with its axes back in the source's order: a transpose view, so no bytes move, or `result` itself for
    axes in order. A held call makes each view again at every call (half a microsecond on loki's Zen 2), so no view
    that changes nothing is made."""
    if order == tuple(range(len(order))):
        return result
    return result.transpose(*(order.index(a) for a in range(len(order))))
