"""The Apple Neural Engine (the NPU) as a plain surface: compile a MIL program, load it, run it on krn tensors in place,
and a float16 matrix product that uses it beside the GPU.

The engine is a float16 matrix accelerator beside the GPU, reached through the private in-memory compiler (CONTRIBUTING
rules 22 and 24), every call of which is in `krn._internals.apple.ane`: this module is the only public way to it. A
program is MIL text. `program(key, mil)` compiles and loads it once for a key and counts it against `LOADED`, the
programs a process may keep (the engine's daemon allows about 128; the oldest of ours is unloaded when another arrives),
`Program.evaluate(inputs, outputs)` runs it on the buffers of krn tensors with no copy, returning once it has finished,
and `unload_all()` gives the programs back. A program costs the engine 0.1 ms or more whatever its size, and its
arithmetic is float16 end to end, so a kernel cannot call it: it serves host operations, alone or beside the GPU.

`matmul(a, b, out)` is the product of float16 matrices on the engine. The engine takes the first rows of the result and
MPS the rest, at the same time, in the share `rows_of` models for the shape (0.61 of the rows at 2048 cubed), or in the
`rows` a caller names. Anything the engine does not take (a type that is not float16, a tensor that is a view or does
not start on a page, a shape the GPU alone does as fast) raises `Declined` with the reason, as `npu.unavailable()`
says why the engine cannot run at all on a machine. The host `@` (`krn.lib.matmul`) reaches it as the body `npu` of one
`General`, and the graph tool lowers the operations it fits to a program of this module.
"""

import logging
from collections.abc import Callable
from functools import cache

from ..._internals.apple import ane
from ..._internals.apple.ane import LOADED, Compilation, Program, Surface, programs, surface_of
from ..._internals.metal_guards import metal_stream
from ...facts.targets import Apple
from ...frontend.memory import Matrix
from ...lib.candidates import Declined
from ...runtime.api import Stream, current_stream
from ...types.numbers.floating import f16
from . import mps

__all__ = [
    "LOADED",
    "Compilation",
    "Program",
    "Surface",
    "matmul",
    "matmul_mil",
    "prepare",
    "program",
    "rows_of",
    "surface_of",
    "unavailable",
    "unload_all",
]

log = logging.getLogger(__name__)
EXTENT = 16384  # the most one dimension of a tensor the engine takes (65,536 from the M5)
LANE = 32  # elements: a row of the engine's tensors is dense where its bytes are a multiple of 64
# seconds a program takes whatever its size (0.100 ms at 256 cubed, 0.34 ms in place at 1024 cubed)
NPU_LATENCY = 120e-6
SPLIT_LATENCY = 100e-6  # seconds a product costs for running on both devices: the GPU's command buffer and the wait
GPU_LATENCY = 40e-6  # seconds a MPS product takes beyond its arithmetic (86 us at 512 cubed)
GPU_RATE = 6.0e12  # FLOP/s of MPS on this GPU for large float16 products (5.8 to 6.1)
SPLIT_FLOP = 1 << 32  # the products below this run on one device: at 1024 cubed (2.1e9) every split measured slower
ADVANTAGE = 1.08  # the factor a split must beat the GPU alone by, which the model's error does not reach


def unavailable() -> str | None:
    """Why the engine cannot run a program on this machine, or None where it can: PyObjC and the private framework."""
    return ane.unavailable_reason()


def program(key: object, mil: str) -> Program:
    """The program of MIL text `mil`, compiled and loaded the first time `key` asks for it and kept until `LOADED`
    others have been used since. A program the daemon refuses raises `Compilation` with its error text."""
    return programs.get(key, lambda: mil)


def unload_all() -> None:
    """Unload every program this process holds."""
    programs.clear()


def matmul_mil(m: int, k: int, n: int) -> str:
    """The MIL of `c = a @ b` for float16 `a` (m, k) and `b` (k, n), both inputs of the program."""
    return (
        ane.MIL_HEADER + f"    func main<ios18>(tensor<fp16, [1, {m}, {k}]> a, tensor<fp16, [1, {k}, {n}]> b) {{\n"
        '        bool tx = const()[name=string("tx"), val=bool(false)];\n'
        '        bool ty = const()[name=string("ty"), val=bool(false)];\n'
        f"        tensor<fp16, [1, {m}, {n}]> c = matmul(transpose_x=tx, transpose_y=ty, x=a, y=b)"
        '[name=string("mm")];\n    } -> (c);\n}\n'
    )


def npu_rate(k: int, n: int) -> float:
    """The FLOP/s the engine reaches on a product whose right operand is (k, n), the rows of the left one being many
    (M4 Pro, 2026-11-30): its weights are streamed through the chip once a row block, so the rate falls with their
    size, and a narrow right operand keeps its lanes idle."""
    if n < 512:
        return 4.5e12
    if k * n <= 1 << 22:
        return 11e12
    return 8.1e12 if k * n <= 1 << 24 else 4.0e12


@cache
def rows_of(m: int, n: int, k: int) -> int:
    """The rows of the product (m, k) by (k, n) the engine takes, the rest going to the GPU, which runs MPS on them at
    the same time: the multiple of `LANE` rows whose two times are the nearest to equal, from the model of the two
    devices that the measured splits fit (`NPU_LATENCY` a program, `GPU_LATENCY` a call, the rates above and
    `GPU_RATE`). 0 where the GPU alone is no more than `ADVANTAGE` slower than the best split, which the engine's
    latency decides for the small products."""
    work = 2 * k * n  # FLOP a row
    split = m * work >= SPLIT_FLOP
    npu = {
        rows: NPU_LATENCY + rows * work / npu_rate(k, n) + (SPLIT_LATENCY if rows < m else 0.0)
        for rows in (range(LANE, m + 1, LANE) if split else (m,))
    }
    gpu = {rows: GPU_LATENCY + (m - rows) * work / GPU_RATE if rows < m else 0.0 for rows in npu}
    best = min(npu, key=lambda rows: max(npu[rows], gpu[rows]))
    alone = GPU_LATENCY + m * work / GPU_RATE
    return best if max(npu[best], gpu[best]) * ADVANTAGE < alone else 0


def refusal(a: Matrix, b: Matrix, out: Matrix) -> str | None:
    """Why the engine cannot multiply `a` by `b` into `out`, or None where it can."""
    if not isinstance(a.device.target, Apple):
        return f"the NPU is Apple's, and {a.device.target.arch} is not"
    if reason := unavailable():
        return reason
    if (a.dtype, b.dtype, out.dtype) != (f16, f16, f16):
        return "the NPU multiplies in float16, so it takes float16 operands and a float16 result"
    (m, k), n = a.shape, b.shape[1]
    if max(m, n, k) > EXTENT or any(extent % LANE for extent in (m, n, k)):
        return f"the NPU takes tensors up to {EXTENT} wide and high in whole rows of {LANE}, and this is {(m, n, k)}"
    return None


def matmul(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, rows: int | None = None, stream: Stream | None = None
) -> Matrix:
    """`out = a @ b` for float16 matrices: the engine takes the first `rows` rows of the result, in place in the three
    buffers, and MPS the rest at the same time on `stream` (the current one). `rows` is a multiple of `LANE` up to the
    extent of `a` (the whole product on the engine alone), and by default the share `rows_of` models, which raises
    `Declined` where the GPU alone is as fast. The call returns once the engine has finished; the GPU's rows are queued
    on the stream, as any kernel is. `out` is made when none is given."""
    return prepare(a, b, out, rows=rows, stream=stream)()


def prepare(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, rows: int | None = None, stream: Stream | None = None
) -> Callable[[], Matrix]:
    """What `matmul` does for these matrices with the program loaded, the surfaces made and the GPU's share prepared:
    the call it returns takes no argument, runs the product and returns `out`."""
    stream = stream or current_stream.get() or a.device.default_stream
    if (queue := metal_stream(stream)) is None:
        raise Declined(f"the engine shares a product with a Metal queue, and a {type(stream).__name__} has none")
    if out is None:
        out = a.device._empty(f16, a.shape[0], b.shape[1])
    if reason := refusal(a, b, out):
        raise Declined(reason)
    (m, k), n = a.shape, b.shape[1]
    taken = rows_of(m, n, k) if rows is None else rows
    if rows is None and not taken:
        raise Declined(
            f"the GPU alone is as fast for a product of {(m, n, k)}: a program costs the NPU "
            f"{NPU_LATENCY * 1e3:.1f} ms whatever its size"
        )
    if not 0 < taken <= m or taken % LANE:
        raise Declined(f"the engine takes whole rows of {LANE} up to {m}, not {taken}")
    surfaces = surface_of(a), surface_of(b), surface_of(out)
    try:
        loaded = programs.get((taken, k, n), lambda: matmul_mil(taken, k, n))
    except Compilation as refused:
        raise Declined(f"the daemon refused the product of {(m, n, k)}: {refused}") from None
    gpu = mps.prepare(a, b, out, first=taken, stream=stream) if taken < m else None
    result = out

    def run() -> Matrix:
        stream.record().wait()
        if gpu is not None:
            gpu()
            queue.flush()
        try:
            loaded.evaluate(surfaces[:2], surfaces[2:])
        except Compilation as refused:
            raise Declined(f"the daemon refused the product of {(m, n, k)}: {refused}") from None
        stream.produced((result,))
        stream.keep(a, b, result)
        return result

    return run
