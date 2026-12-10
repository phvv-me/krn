from ... import Blocks, Matrix, Tensor, block, kernel, math
from ... import types as T
from .constants import AFFINE, AT_HIGHEST, AT_LOWEST, AT_MEAN, EXP, LOG, Center, Write
from .kinds import MeanAbs, Norm, Range, Rms, Scale
from .log_softmax import LogSoftmax
from .partials import PARTS, Plan, allocate, center_parts, chunk_peaks, chunk_sums, totals
from .softmax import Softmax

LANES = 512  # the threads of a block of a GPU (`Target.block_lanes`)
BLOCKS = 2048
STEP = 8192
LEAST_DIVISOR = 1.1754943508222875e-38  # 2**-126: a divisor from here to 2**126 has a normal reciprocal
MOST_DIVISOR = 8.507059173023462e37  # 2**126


@kernel
def write_chunk(x, parts, y, scale, plan):
    """Finish the line's center and divisor from its partials and write this block's chunk.

    An exponential is divided as `math.softmax` divides: times the reciprocal, corrected by two fused multiply-adds.
    An affine write does the same where its divisor's reciprocal is normal. The quotient is then IEEE's wherever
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
            weights = math.exp(x[row, start : start + STEP].to(T.f32) - anchor - offset)
            first = weights * inverse
            y[row, start : start + STEP] = math.fma(math.fma(first, -divisor, weights), inverse, first)
        elif plan.write == AFFINE and invertible:
            moved = x[row, start : start + STEP].to(T.f32) - anchor - offset
            first = moved * inverse
            y[row, start : start + STEP] = math.fma(math.fma(first, -divisor, moved), inverse, first)
        else:
            y[row, start : start + STEP] = (x[row, start : start + STEP].to(T.f32) - anchor - offset) / divisor


@kernel
def chunk_write[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], scale, plan: Plan) -> None:
    write_chunk(x, parts, y, scale, plan)


@kernel
def line_block[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], scale, plan: Plan) -> None:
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
    _run(lines, out, AT_HIGHEST, LogSoftmax(), LOG)


def _needs(center: Center, scale: Scale) -> tuple[bool, bool, bool]:
    """Whether the center and the scale read the moments (the shifted sum and sum of squares), the peaks (the largest
    and smallest value) and the sum of magnitudes of a line."""
    first = isinstance(scale, MeanAbs) or (isinstance(scale, Norm) and scale.ord == 1)
    second = isinstance(scale, Rms) or (isinstance(scale, Norm) and scale.ord == 2)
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
    """One launch when each line is one chunk, else two: the chunks' partials, then each chunk's write."""
    count, span = rows.shape
    lanes = rows.device.target.block_lanes(LANES)
    plan = _plan(count, span, across, lanes, write, center, needs)
    chunks = across * plan.pieces
    parts = allocate(rows, count // across, chunks)
    launch = Blocks(count // across, plan.pieces, across, threads=lanes)
    if chunks == 1:
        line_block(rows, parts, out, scale, plan, launch=launch)
        return
    (chunk_sums if write == AFFINE else chunk_peaks)(rows, parts, plan, launch=launch)
    chunk_write(rows, parts, out, scale, plan, launch=launch)


def _plan(
    count: int, span: int, across: int, lanes: int, write: Write, center: Center, needs: tuple[bool, bool, bool]
) -> Plan:
    """The plan of `count` matrix rows of `span` values, `across` of them a line, in blocks of `lanes` threads, with
    the partials it `needs`."""
    pieces = max(1, min(BLOCKS // count, span // lanes))
    chunk = -(-span // (pieces * STEP)) * STEP
    moments, peaks, magnitudes = needs
    return Plan(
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
