from ... import Blocks, Matrix, Tensor, block, kernel, math
from ... import types as T
from .constants import AT_HIGHEST
from .kinds import Scale
from .log_softmax import LogSoftmax
from .partials import Plan, allocate, chunk_peaks, chunk_sums, middle
from .softmax import Softmax

LANES = 512
BLOCKS = 2048
STEP = 8192
AFFINE = 0
EXP = 1
LOG = 2


@kernel
def write_chunk(x, parts, y, scale, plan):
    """Finish the line's center and divisor from its partials and write this block's chunk.

    A line of one chunk is written by the block that kept its partials, and a longer line's chunks are taken in
    reverse."""
    chunks = -(-x.shape[1] // plan.chunk)
    row = block.index().x if chunks == 1 else x.shape[0] - 1 - block.index().x
    part = chunks - 1 - block.index().y
    found = middle(parts, row, plan)
    divisor = scale.chunks(parts, row, found, plan)
    if plan.write == LOG:
        found, divisor = found + math.log(divisor), 1.0
    for start in range(part * plan.chunk, (part + 1) * plan.chunk, STEP):
        if plan.write == EXP:
            y[row, start : start + STEP] = math.exp(x[row, start : start + STEP].to(T.f32) - found) / divisor
        else:
            y[row, start : start + STEP] = (x[row, start : start + STEP].to(T.f32) - found) / divisor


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


def affine(lines: Tensor, out: Tensor, center: int, scale: Scale) -> None:
    """`(x - center) / scale` on each long line, the center a code of `constants`."""
    _run(lines, out, center, scale, AFFINE)


def softmax(lines: Tensor, out: Tensor) -> None:
    """The softmax of each long line."""
    _run(lines, out, AT_HIGHEST, Softmax(), EXP)


def log_softmax(lines: Tensor, out: Tensor) -> None:
    """The log softmax of each long line."""
    _run(lines, out, AT_HIGHEST, LogSoftmax(), LOG)


def _run(lines: Tensor, out: Tensor, center: int, scale: Scale, write: int) -> None:
    """One launch when each line is one chunk, else two: the chunks' partials, then each chunk's write."""
    outer, length = lines.shape
    plan, chunks = _plan(outer, length, write, center)
    parts = allocate(lines, chunks)
    launch = Blocks(outer, chunks, threads=LANES)
    if chunks == 1:
        line_block(lines, parts, out, scale, plan, launch=launch)
        return
    (chunk_sums if write == AFFINE else chunk_peaks)(lines, parts, plan, launch=launch)
    chunk_write(lines, parts, out, scale, plan, launch=launch)


def _plan(outer: int, length: int, write: int, center: int) -> tuple[Plan, int]:
    """The plan of lines of `length` values, `outer` of them, and the count of chunks each is cut into."""
    chunks = max(1, min(BLOCKS // outer, length // LANES))
    chunk = -(-length // (chunks * STEP)) * STEP
    return Plan(chunk=chunk, lanes=LANES, length=T.f32(length), write=write, center=center), -(-length // chunk)
