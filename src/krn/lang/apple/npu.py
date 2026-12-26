"""The Apple Neural Engine (the NPU) as a plain surface: compile a MIL program, load it, run it on krn tensors in place,
and a float16 matrix product that uses it beside the GPU.

The engine is a matrix accelerator beside the GPU, reached through the private in-memory compiler (CONTRIBUTING rules 22
and 24), every call of which is in `krn._internals.apple.ane`: this module is the only public way to it. A program is
MIL text, as `mil` writes it. `program(key, text)` compiles and loads it once for a key and keeps it among the 100 a
process may hold (the engine's daemon allows about 128; the oldest of ours is unloaded when another arrives),
`Program.evaluate(inputs, outputs)` runs it on the buffers of krn tensors with no copy, returning once it has finished,
and `unload_all()` gives the programs back. A program costs the engine 0.1 ms or more whatever its size, so a kernel
cannot call it: it serves host operations, alone or beside the GPU.

`matmul(a, b, out)` is the product of float16 matrices on the engine. The engine takes the first rows of the result and
MPS the rest, at the same time. The share lets both finish together (0.61 of the rows at 2048 cubed on an M4 Pro, 0.13
on an M5 Ultra, whose two engines divide them), or a caller names the `rows`. Anything the engine does not take (a type
that is not float16, a tensor that is a view or does not start on a page) raises `Declined` with the reason, as
`npu.unavailable()` says why the engine cannot run at all on a machine. The host `@` (`krn.la.matmul`) reaches it by
name alone, as the body `npu` of one `General`, and the graph tool lowers the operations it fits to a program of this
module.

The engine rounds the product of two entries to a multiple of 2**-16 and loses a sum that passes 65,504 on the way. A
product of entries near 1 is as exact as MPS's. One whose entries all lie under 1/64 is 10% off, and under 1/512 it is
zero, so scale such operands by a power of two first.
"""

import logging
from collections.abc import Callable, Hashable
from functools import partial
from itertools import pairwise
from math import lcm

from ..._internals.apple import ane, metal_stream, product_stream
from ..._internals.apple.ane import Compilation, Program, Surface, evaluate_together, programs, surface_of
from ...facts.targets import Apple
from ...frontend.memory import Matrix
from ...frontend.tensor import Tensor
from ...hw.apple.native import neural_engine_count
from ...ops.candidates import Declined
from ...ops.graph_ir import Net
from ...runtime.api import Stream, current_stream
from ...types.numbers.floating import f16
from . import mil, mps
from .constants import EXTENT, LANE

__all__ = [
    "Compilation",
    "Program",
    "Surface",
    "matmul",
    "prepare",
    "program",
    "surface_of",
    "unavailable",
    "unload_all",
]

log = logging.getLogger(__name__)
SPLIT_FLOP = 1 << 32
RATE = 13e12
DEEP_RATES = ((1024, RATE), (2048, 10e12), (4096, 8e12), (8192, 3.1e12), (EXTENT, 2e12))
"""The FLOP/s of one engine for products up to each inner extent (M4 Pro and M5 Ultra, 2026-12-22)."""


def unavailable() -> str | None:
    """Why the engine cannot run a program on this machine, or None where it can: PyObjC and the private framework."""
    return ane.unavailable_reason()


def program(key: Hashable, text: str) -> Program:
    """The program of MIL `text`, compiled and loaded the first time `key` asks for it.

    It is kept until 100 others have been used since. Use `p.bind(named_inputs, named_outputs)` to obtain the port
    order for `p.evaluate`. A program the daemon refuses raises `Compilation` with its error text."""
    return programs.get(key, lambda: text)


def unload_all() -> None:
    """Unload every program this process holds."""
    programs.clear()


def _engine_rate(k: int, n: int) -> float:
    """The FLOP/s of one engine on a product of many rows by a right operand of (k, n).

    A right operand under 256 rows or 512 columns leaves lanes idle."""
    deep = next(rate for depth, rate in DEEP_RATES if k <= depth)
    return min(deep, RATE * k / 256, RATE * n / 512)


def _most_rows(a: Matrix) -> int:
    """The most rows of a product the engines take with `a` on its left: whole lanes, up to their extent."""
    return min(a.shape[0], EXTENT) // LANE * LANE


def _rows_of(a: Matrix, b: Matrix) -> int:
    """The rows of `a @ b` for the engines, the rest going to MPS on the GPU at the same time.

    Each side takes rows by its rate, so both finish together: the engines at `DEEP_RATES`, the GPU at its peak. A
    product up to `SPLIT_FLOP` goes whole to the engines, since splits of one gained under 10% on an M4 Pro and at some
    shares lost half. So does any product beside a GPU whose rate is unknown."""
    (m, k), n = a.shape, b.shape[1]
    work = 2.0 * m * k * n
    gpu = a.device.adapter.peak.seconds(work, "f16")
    if work <= SPLIT_FLOP or gpu is None:
        return _most_rows(a)
    engines = work / (neural_engine_count() * _engine_rate(k, n))
    return max(LANE, min(_most_rows(a), round(m * gpu / (gpu + engines) / LANE) * LANE))


def _refusal(a: Matrix, b: Matrix, out: Matrix | None) -> str | None:
    """Why the engine cannot multiply `a` by `b` into `out`, or None where it can."""
    if not isinstance(a.device.target, Apple):
        return f"the NPU is Apple's, and {a.device.target.arch} is not"
    if reason := unavailable():
        return reason
    if any(each is not None and (each.dtype != f16 or len(each.shape) != 2) for each in (a, b, out)):
        return "the NPU multiplies in float16, so it takes float16 matrices and a float16 result"
    (m, k), n = a.shape, b.shape[1]
    if m < LANE or min(n, k) < 1 or max(n, k) > EXTENT or n % LANE or k % LANE:
        return f"the NPU needs at least {LANE} rows and widths divisible by {LANE} up to {EXTENT}, got {(m, n, k)}"
    return None


def matmul(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, rows: int | None = None, stream: Stream | None = None
) -> Matrix:
    """`out = a @ b` for float16 matrices: the engine takes the first `rows` rows of the result, in place in the three
    buffers, and MPS the rest at the same time on `stream` (the current one). `rows` is a multiple of `LANE` up to
    `min(a.shape[0], EXTENT)`, a share by their rates when none is given, and a chip of two engines divides them. MPS
    can handle a longer or unaligned suffix. When the engine finishes, the GPU's rows are queued on the stream, as any
    kernel is. `out` is made when none is given."""
    return prepare(a, b, out, rows=rows, stream=stream)()


def _ranges(rows: int, *tensors: Tensor) -> list[range]:
    """The first `rows` rows of `tensors`, one range an engine, each starting on a page of every tensor."""
    step = lcm(LANE, *(ane.rows_a_page(each) for each in tensors))
    steps, engines = -(-rows // step), neural_engine_count()
    starts = sorted({steps * engine // engines * step for engine in range(engines)})
    return [range(start, stop) for start, stop in pairwise([*starts, rows])]


def _evaluation(a: Matrix, b: Matrix, out: Matrix, engine: int, rows: range) -> Callable[[], None]:
    """The run of one engine's program for the rows `rows` of `a @ b`, over the tensors' own buffers."""
    count, (k, n) = len(rows), b.shape
    loaded = programs.get((engine, count, k, n), lambda: mil.product(count, k, n, name=f"mm{engine}"))
    ports = loaded.bind({"a": surface_of(a, rows.start), "b": surface_of(b)}, {"c": surface_of(out, rows.start)})
    return partial(loaded.evaluate, *ports)


def prepare(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, rows: int | None = None, stream: Stream | None = None
) -> Callable[[], Matrix]:
    """What `matmul` does for these matrices with the program loaded, the surfaces made and the GPU's share prepared:
    the call it returns takes no argument, runs the product and returns `out`."""
    if reason := _refusal(a, b, out):
        raise Declined(reason)
    stream = product_stream(a, b, out, stream)
    if (queue := metal_stream(stream)) is None:
        raise Declined(f"the engine shares a product with a Metal queue, and a {type(stream).__name__} has none")
    result = a.device._empty(f16, a.shape[0], b.shape[1]) if out is None else out
    taken = _rows_of(a, b) if rows is None else rows
    if not 0 < taken <= _most_rows(a) or taken % LANE:
        raise Declined(f"the engine takes whole rows of {LANE} up to {_most_rows(a)}, not {taken}")
    engines = [_evaluation(a, b, result, *part) for part in enumerate(_ranges(taken, a, result))]
    gpu = mps.prepare(a, b, result, first=taken, stream=stream) if taken < a.shape[0] else None

    def run() -> Matrix:
        stream.sync()
        if gpu is not None:
            gpu()
            queue.flush()
        evaluate_together(engines)
        stream.produced((result,))
        stream.keep(a, b, result)
        return result

    return run


def prepare_graph(program: Net, *tensors: Tensor) -> Callable[[], None]:
    """What running `program` on `tensors` (its inputs, then its outputs) does on the engine, with the program compiled
    and loaded once and the surfaces made: the call it returns runs the whole graph in one evaluation. It raises
    `Declined`, naming the reason, for an operation, type, shape or tensor the engine does not take."""
    stream = current_stream.get() or tensors[0].device.default_stream
    if metal_stream(stream) is None:
        raise Declined(f"the engine shares a graph with a Metal queue, and a {type(stream).__name__} has none")
    if not isinstance(tensors[0].device.target, Apple):
        raise Declined(f"the NPU is Apple's, and {tensors[0].device.target.arch} is not")
    if reason := unavailable():
        raise Declined(reason)
    if any(id in program.inputs for id in program.outputs):
        raise Declined("the engine returns what it computes, not an input")
    text = mil.graph(program)
    surfaces = [surface_of(each) for each in tensors]
    loaded = programs.get(("graph", program.key), lambda: text)
    count = len(program.inputs)
    outputs = tensors[count:]
    ports = loaded.bind(
        {f"v{id}": surface for id, surface in zip(program.inputs, surfaces[:count], strict=True)},
        {f"v{id}": surface for id, surface in zip(program.outputs, surfaces[count:], strict=True)},
    )

    def run() -> None:
        stream.sync()
        loaded.evaluate(*ports)
        stream.produced(outputs)
        stream.keep(*tensors)

    return run
