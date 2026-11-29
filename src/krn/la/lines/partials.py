from ... import Const, Matrix, Tensor, block, cg, kernel, math, struct
from ... import types as T
from ...runtime.factories import empty
from .constants import AT_HIGHEST, AT_LOWEST, AT_MEAN

SUM = 0
SQUARES = 1
HIGHEST = 2
LOWEST = 3
MAGNITUDES = 4
SHIFT = 5
PARTS = 6


@struct
class Plan:
    """The chunks of long lines: the values of a chunk, the chunks a matrix row is cut into (a line is one row, or
    one row of every stride of lines), the lanes of a block, the line length, the write (`AFFINE`, `EXP` or `LOG`),
    the center (a code of `constants`), and the partials the center and the scale read: the shifted sum and sum of
    squares, the largest and smallest value, the sum of magnitudes."""

    chunk: Const[int]
    pieces: Const[int]
    lanes: Const[int]
    length: T.f32
    write: Const[int]
    center: Const[int]
    moments: Const[bool] = True
    peaks: Const[bool] = True
    magnitudes: Const[bool] = True


@kernel
def chunk_sums[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], plan: Plan) -> None:
    group = cg.this_thread_block()
    line, part, lane = block.index().x, block.index().y, block.thread_rank()
    row, piece = line + part // plan.pieces * parts.shape[0], part % plan.pieces
    shift = x[line, 0].to(T.f32)
    total, squares, magnitudes = 0.0, 0.0, 0.0
    top, low = -math.inf, math.inf
    for column in range(piece * plan.chunk + lane, min((piece + 1) * plan.chunk, x.shape[1]), plan.lanes):
        value = x[row, column].to(T.f32)
        if plan.moments:
            total += value - shift
            squares += (value - shift) * (value - shift)
        if plan.peaks:
            top, low = max(top, value), min(low, value)
        if plan.magnitudes:
            magnitudes += math.abs(value)
    if plan.moments:
        total, squares = group.reduce(total, cg.plus), group.reduce(squares, cg.plus)
    if plan.peaks:
        top, low = group.reduce(top, cg.greater), group.reduce(low, cg.less)
    if plan.magnitudes:
        magnitudes = group.reduce(magnitudes, cg.plus)
    if lane == 0:
        parts[line, PARTS * part + SUM] = total
        parts[line, PARTS * part + SQUARES] = squares
        parts[line, PARTS * part + HIGHEST] = top
        parts[line, PARTS * part + LOWEST] = low
        parts[line, PARTS * part + MAGNITUDES] = magnitudes
        parts[line, PARTS * part + SHIFT] = shift


@kernel
def chunk_peaks[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], plan: Plan) -> None:
    group = cg.this_thread_block()
    line, part, lane = block.index().x, block.index().y, block.thread_rank()
    row, piece = line + part // plan.pieces * parts.shape[0], part % plan.pieces
    top, total = -math.inf, 0.0
    for column in range(piece * plan.chunk + lane, min((piece + 1) * plan.chunk, x.shape[1]), plan.lanes):
        value = x[row, column].to(T.f32)
        new = max(top, value)
        total = total * math.exp(top - new) + math.exp(value - new)
        top = new
    peak = group.reduce(top, cg.greater)
    total = group.reduce(total * math.exp(top - peak), cg.plus)
    if lane == 0:
        parts[line, PARTS * part + SUM] = total
        parts[line, PARTS * part + HIGHEST] = peak


@kernel
def folded(parts, row, slot, plan):
    """The sum of one slot of a line's chunk partials, met over the block."""
    total = 0.0
    for part in range(cg.this_thread_block().thread_rank(), parts.shape[1] // PARTS, plan.lanes):
        total += parts[row, PARTS * part + slot]
    return cg.this_thread_block().reduce(total, cg.plus)


@kernel
def highest(parts, row, plan):
    """The largest value of a line, met over the block from its chunks' largest."""
    top = -math.inf
    for part in range(cg.this_thread_block().thread_rank(), parts.shape[1] // PARTS, plan.lanes):
        top = max(top, parts[row, PARTS * part + HIGHEST])
    return cg.this_thread_block().reduce(top, cg.greater)


@kernel
def lowest(parts, row, plan):
    """The smallest value of a line, met over the block from its chunks' smallest."""
    low = math.inf
    for part in range(cg.this_thread_block().thread_rank(), parts.shape[1] // PARTS, plan.lanes):
        low = min(low, parts[row, PARTS * part + LOWEST])
    return cg.this_thread_block().reduce(low, cg.less)


@kernel
def squares_about(parts, row, middle, plan):
    """The sum of squares of a line's distances from `middle`, q - 2 d t + n d^2 from the shifted sums."""
    moved = middle - parts[row, SHIFT]
    total = folded(parts, row, SUM, plan)
    return folded(parts, row, SQUARES, plan) - 2 * moved * total + plan.length * moved * moved


@kernel
def magnitudes_about(parts, row, middle, plan):
    """The sum of magnitudes of a line's distances from `middle`."""
    moved = folded(parts, row, SUM, plan) - plan.length * (middle - parts[row, SHIFT])
    low, top, magnitudes = lowest(parts, row, plan), highest(parts, row, plan), folded(parts, row, MAGNITUDES, plan)
    return moved if middle == low else -moved if middle == top else magnitudes


@kernel
def middle(parts, row, plan):
    """The center the plan names, met over the block from the line's partials."""
    if plan.center == AT_MEAN:
        found = mean_of(parts, row, plan)
    elif plan.center == AT_LOWEST:
        found = lowest(parts, row, plan)
    elif plan.center == AT_HIGHEST:
        found = highest(parts, row, plan)
    else:
        found = 0.0
    return found


@kernel
def mean_of(parts, row, plan):
    """The mean of a line, from the shift and the shifted sum."""
    return parts[row, SHIFT] + folded(parts, row, SUM, plan) / plan.length


@kernel
def exponentials_about(parts, row, middle, plan):
    """The sum of exp(x - middle) over a line, from its chunks' sums each scaled to its own maximum."""
    total = 0.0
    for part in range(cg.this_thread_block().thread_rank(), parts.shape[1] // PARTS, plan.lanes):
        total += parts[row, PARTS * part + SUM] * math.exp(parts[row, PARTS * part + HIGHEST] - middle)
    return cg.this_thread_block().reduce(total, cg.plus)


def allocate(rows: Tensor, lines: int, chunks: int) -> Tensor:
    """The partials of each line's chunks, `chunks` a line."""
    return empty((lines, PARTS * chunks), dtype=T.f32, device=rows.device)
