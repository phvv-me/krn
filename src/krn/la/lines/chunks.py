from ... import Blocks, Matrix, Tensor, block, kernel, math
from ... import types as T
from ..._internals.il.row_walk import RowWalk
from ...compiler.dtypes import from_sketch
from .constants import AFFINE, AT_HIGHEST, AT_LOWEST, AT_MEAN, EXP, LOG, Center, Write
from .kinds import Norm, Range, Scale
from .partials import PARTS, Plan, allocate, center_parts, chunk_peaks, chunk_sums, totals
from .softmax import Softmax

STEP = 8192
LEAST_DIVISOR = 1.1754943508222875e-38
MOST_DIVISOR = 8.507059173023462e37


@kernel
def write_chunk[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], scale: Scale, plan: Plan) -> None:
    """Finish the line's center and divisor from its partials and write this block's chunk.

    An exponential is divided as `math.softmax` divides, times the reciprocal. An affine write corrects that product
    by two fused multiply-adds where its divisor's reciprocal is normal: the quotient is then IEEE's wherever
    |x - center| is at least 2**-102 and the quotient lies between 2**-125 and the largest float; nearer zero it can
    miss by an ulp or give +0 for -0, and past the largest float it is NaN for an infinity. A log softmax anchors at
    the maximum and offsets by the log of the sum, so the exact `x - max` comes first."""
    chunks = parts.shape[1] // PARTS
    line = block.index().x if chunks == 1 else parts.shape[0] - 1 - block.index().x
    piece, run = plan.pieces - 1 - block.index().y, plan.across - 1 - block.index().z
    row = line + run * parts.shape[0]
    sums = totals(parts, line, plan)
    anchor, offset = center_parts(sums, plan)
    divisor = scale.chunks(parts, line, anchor + offset, plan, sums)
    if plan.write == LOG:
        anchor, offset, divisor = anchor + offset, math.log(divisor), 1.0
    inverse = 1.0 / divisor
    invertible = abs(divisor) >= LEAST_DIVISOR and abs(divisor) <= MOST_DIVISOR
    for start in range(piece * plan.chunk, (piece + 1) * plan.chunk, STEP):
        if plan.write == EXP:
            y[row, start : start + STEP] = math.exp(x[row, start : start + STEP].to(T.f32) - anchor - offset) * inverse
        elif plan.write == AFFINE and invertible:
            moved = x[row, start : start + STEP].to(T.f32) - anchor - offset
            first = moved * inverse
            y[row, start : start + STEP] = math.fma(math.fma(first, -divisor, moved), inverse, first)
        else:
            y[row, start : start + STEP] = (x[row, start : start + STEP].to(T.f32) - anchor - offset) / divisor


@kernel
def chunk_write[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], scale: Scale, plan: Plan) -> None:
    write_chunk(x, parts, y, scale, plan)


@kernel
def line_block[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], scale: Scale, plan: Plan) -> None:
    if plan.write == AFFINE:
        chunk_sums(x, parts, plan)
    else:
        chunk_peaks(x, parts, plan)
    block.sync()
    write_chunk(x, parts, y, scale, plan)


def affine(rows: Tensor, out: Tensor, center: Center, scale: Scale, across: int = 1) -> None:
    """`(x - center) / scale` on each long line, the center a code of `constants`. A line is one matrix row, or with
    `across` the rows a stride of lines apart: row `o * lines + k` for each `o` below `across`."""
    _run(rows, out, center, scale, AFFINE, across, _needs(center, scale))


def softmax(lines: Tensor, out: Tensor) -> None:
    """The softmax of each long line."""
    _run(lines, out, AT_HIGHEST, Softmax(), EXP)


def log_softmax(lines: Tensor, out: Tensor) -> None:
    """The log softmax of each long line."""
    _run(lines, out, AT_HIGHEST, Softmax(), LOG)


def _needs(center: Center, scale: Scale) -> tuple[bool, bool, bool]:
    """Whether the center and the scale read the moments (the shifted sum and sum of squares), the peaks (the largest
    and smallest value) and the sum of magnitudes of a line."""
    first = isinstance(scale, Norm) and scale.ord == 1
    second = isinstance(scale, Norm) and scale.ord == 2
    peaks = isinstance(scale, Range) or (isinstance(scale, Norm) and scale.ord not in (1, 2))
    return center == AT_MEAN or first or second, center in (AT_LOWEST, AT_HIGHEST) or first or peaks, first


def _run(
    rows: Tensor,
    out: Tensor,
    center: Center,
    scale: Scale,
    write: Write,
    across: int = 1,
    needs: tuple[bool, bool, bool] = (False, False, False),
) -> None:
    """Two launches, the chunks' partials and each chunk's write, or one where a line is one chunk.

    A block of one thread, as on a CPU, always takes two: it gains nothing from one, whose sums together reserve more
    shared memory than it has."""
    count, span = rows.shape
    moved = span * (2 * from_sketch(rows.dtype).bits + from_sketch(out.dtype).bits) // 8
    walk = RowWalk(moved=moved, computed=5 * span, added=int(across == 1), again=True)
    lanes, pieces = walk.cut(rows.device.target, count, span)
    chunk = -(-span // (pieces * STEP)) * STEP
    moments, peaks, magnitudes = needs
    plan = Plan(
        chunk=chunk,
        pieces=-(-span // chunk),
        across=across,
        lanes=lanes,
        length=T.f32(across * span),
        write=write,
        center=center,
        moments=moments,
        peaks=peaks,
        magnitudes=magnitudes,
    )
    chunks = across * plan.pieces
    parts = allocate(rows, count // across, chunks)
    launch = Blocks(count // across, plan.pieces, across, threads=lanes)
    if chunks == 1 and lanes > 1:
        line_block(rows, parts, out, scale, plan, launch=launch)
        return
    (chunk_sums if write == AFFINE else chunk_peaks)(rows, parts, plan, launch=launch)
    chunk_write(rows, parts, out, scale, plan, launch=launch)
