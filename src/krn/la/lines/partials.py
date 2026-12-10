from typing import Literal as L

from ... import Matrix, Tensor, block, cg, kernel, math, struct
from ... import types as T
from ...runtime.factories import empty
from .constants import AT_HIGHEST, AT_LOWEST, AT_MEAN

SUM = 0
SQUARES = 1
HIGHEST = 2
LOWEST = 3
FIRST_MOMENT = 4  # signed for mean centering, absolute for magnitude reductions
SHIFT = 5
PARTS = 6
# The values a block of one lane sums apart before it adds them to its totals, since it has no tree of lanes to meet its
# values in: a CPU's one float32 sum of a chunk of 8,192 moved a layer norm's center by 2e-6 of a deviation on lines of
# 20,000 (test_normalize, M4 Pro CPU). The lanes of a GPU block keep one run each, since runs in them took the float16
# and bfloat16 layer norm of 100 lines of 10**6 from 0.82 ms to 1.15 ms on GH200 (krn-check-1206-cpu-line-chunks).
RUN = 64


@struct
class Plan:
    """The chunks of long lines: the values of a chunk, the chunks a matrix row is cut into, the rows a line spans (a
    line is one row, or one row of every stride of lines), the lanes of a block, the line length, the write
    (`AFFINE`, `EXP` or `LOG`), the center (a code of `constants`), and the partials the center and the scale read: the
    shifted sum and sum of squares, the largest and smallest value, the sum of magnitudes. A launch is the lines by the
    pieces by the rows, so a block finds its chunk without a division."""

    chunk: int
    pieces: int
    across: int
    lanes: int
    length: T.f32
    write: L[0, 1, 2]
    center: L[0, 1, 2, 3]
    moments: bool = True
    peaks: bool = True
    magnitudes: bool = True


@kernel
def chunk_sums[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], plan: Plan) -> None:
    group = cg.this_thread_block()
    line, piece, run, lane = block.index().x, block.index().y, block.index().z, block.thread_rank()
    part, row = run * plan.pieces + piece, line + run * parts.shape[0]
    shift = x[line, 0].to(T.f32)
    begin, stop = piece * plan.chunk + lane, min((piece + 1) * plan.chunk, x.shape[1])
    if plan.lanes == 1:
        total, squares, first = 0.0, 0.0, 0.0
        top, low = -math.inf, math.inf
        for start in range(begin, stop, RUN):
            run_total, run_squares, run_first, run_top, run_low = lane_sums(
                x, row, start, min(start + RUN, stop), shift, plan
            )
            total, squares, first = total + run_total, squares + run_squares, first + run_first
            top, low = max(top, run_top), min(low, run_low)
    else:
        total, squares, first, top, low = lane_sums(x, row, begin, stop, shift, plan)
    if plan.moments:
        total, squares = group.reduce(total, cg.plus), group.reduce(squares, cg.plus)
    if plan.peaks:
        top, low = group.reduce(top, cg.greater), group.reduce(low, cg.less)
    if plan.center == AT_MEAN or plan.magnitudes:
        first = group.reduce(first, cg.plus)
    if lane == 0:
        parts[line, PARTS * part + SUM] = total
        parts[line, PARTS * part + SQUARES] = squares
        parts[line, PARTS * part + HIGHEST] = top
        parts[line, PARTS * part + LOWEST] = low
        parts[line, PARTS * part + FIRST_MOMENT] = first
        parts[line, PARTS * part + SHIFT] = shift


@kernel
def lane_sums(x, row, start, stop, shift, plan):
    """A lane's shifted sum, sum of squares, sum of values or magnitudes, largest and smallest value over the columns
    of `row` from `start` to `stop`, a block's lanes apart, each only where the plan reads it."""
    total, squares, first = 0.0, 0.0, 0.0
    top, low = -math.inf, math.inf
    for column in range(start, stop, plan.lanes):
        value = x[row, column].to(T.f32)
        if plan.moments:
            total += value - shift
            squares += (value - shift) * (value - shift)
        if plan.peaks:
            top, low = max(top, value), min(low, value)
        if plan.center == AT_MEAN:
            first += value
        elif plan.magnitudes:
            first += math.abs(value)
    return total, squares, first, top, low


@kernel
def chunk_peaks[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], plan: Plan) -> None:
    group = cg.this_thread_block()
    line, piece, run, lane = block.index().x, block.index().y, block.index().z, block.thread_rank()
    part, row = run * plan.pieces + piece, line + run * parts.shape[0]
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
def totals(parts, row, plan):
    """A line's totals, met over the block from its chunks' partials in one pass, each only where the plan reads it:
    the shifted sum and sum of squares, the sum of values or magnitudes, the largest and smallest value, and the
    shift. Every load of the pass is in flight at once, and no total is folded twice."""
    shift = parts[row, SHIFT]
    total, squares, first = 0.0, 0.0, 0.0
    top, low = -math.inf, math.inf
    for part in range(cg.this_thread_block().thread_rank(), parts.shape[1] // PARTS, plan.lanes):
        if plan.moments:
            total += parts[row, PARTS * part + SUM]
            squares += parts[row, PARTS * part + SQUARES]
        if plan.peaks or plan.center == AT_HIGHEST:
            top = max(top, parts[row, PARTS * part + HIGHEST])
        if plan.peaks or plan.center == AT_LOWEST:
            low = min(low, parts[row, PARTS * part + LOWEST])
        if plan.center == AT_MEAN or plan.magnitudes:
            first += parts[row, PARTS * part + FIRST_MOMENT]
    group = cg.this_thread_block()
    if plan.moments:
        total, squares = group.reduce(total, cg.plus), group.reduce(squares, cg.plus)
    if plan.peaks or plan.center == AT_HIGHEST:
        top = group.reduce(top, cg.greater)
    if plan.peaks or plan.center == AT_LOWEST:
        low = group.reduce(low, cg.less)
    if plan.center == AT_MEAN or plan.magnitudes:
        first = group.reduce(first, cg.plus)
    return total, squares, first, top, low, shift


@kernel
def squares_about(sums, middle, plan):
    """The sum of squares of a line's distances from `middle`, q - 2 d t + n d^2 from the shifted sums."""
    total, squares, _, _, _, shift = sums
    moved = middle - shift
    if plan.center == AT_MEAN:
        return squares - total * (total / plan.length)
    return squares - 2 * moved * total + plan.length * moved * moved


@kernel
def magnitudes_about(sums, middle, plan):
    """The sum of magnitudes of a line's distances from `middle`."""
    total, _, magnitudes, top, low, shift = sums
    moved = total - plan.length * (middle - shift)
    return moved if middle == low else -moved if middle == top else magnitudes


@kernel
def center_parts(sums, plan):
    """Keep a large common offset separate. Use the raw mean near zero where adding back the shift loses precision."""
    total, _, first, top, low, shift = sums
    anchor, offset = T.f32(0), T.f32(0)
    if plan.center == AT_MEAN:
        raw = first / plan.length
        delta = total / plan.length
        shifted = math.abs(delta) < math.abs(raw)
        anchor = shift if shifted else 0.0
        offset = delta if shifted else raw
    elif plan.center == AT_LOWEST:
        offset = low
    elif plan.center == AT_HIGHEST:
        offset = top
    return anchor, offset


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
