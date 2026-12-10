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
from ..._internals.metal_guards import metal_stream, product_stream
from ...facts.targets import Apple
from ...frontend.memory import Matrix
from ...frontend.tensor import Tensor
from ...lib.candidates import Declined
from ...lib.graph_ir import Net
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
    others have been used since. Use `p.bind(named_inputs, named_outputs)` to obtain the port order for `p.evaluate`.
    A program the daemon refuses raises `Compilation` with its error text."""
    return programs.get(key, lambda: mil)


def unload_all() -> None:
    """Unload every program this process holds."""
    programs.clear()


def matmul_mil(m: int, k: int, n: int, *, batches: int = 1) -> str:
    """A native FP16 product over equally sized stacks of matrices."""
    return (
        ane.MIL_HEADER + f"    func main<ios18>(tensor<fp16, [{batches}, {m}, {k}]> a, "
        f"tensor<fp16, [{batches}, {k}, {n}]> b) {{\n"
        '        bool tx = const()[name=string("tx"), val=bool(false)];\n'
        '        bool ty = const()[name=string("ty"), val=bool(false)];\n'
        f"        tensor<fp16, [{batches}, {m}, {n}]> c = matmul(transpose_x=tx, transpose_y=ty, x=a, y=b)"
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
    if m < LANE:
        return 0
    work = 2 * k * n  # FLOP a row
    split = m * work >= SPLIT_FLOP or m % LANE != 0 or m > EXTENT
    npu = {
        rows: NPU_LATENCY + rows * work / npu_rate(k, n) + (SPLIT_LATENCY if rows < m else 0.0)
        for rows in (range(LANE, min(m, EXTENT) + 1, LANE) if split else (m,))
    }
    gpu = {rows: GPU_LATENCY + (m - rows) * work / GPU_RATE if rows < m else 0.0 for rows in npu}
    best = min(npu, key=lambda rows: max(npu[rows], gpu[rows]))
    alone = GPU_LATENCY + m * work / GPU_RATE
    return best if max(npu[best], gpu[best]) * ADVANTAGE < alone else 0


def refusal(a: Matrix, b: Matrix, out: Matrix | None) -> str | None:
    """Why the engine cannot multiply `a` by `b` into `out`, or None where it can."""
    if not isinstance(a.device.target, Apple):
        return f"the NPU is Apple's, and {a.device.target.arch} is not"
    if reason := unavailable():
        return reason
    if a.dtype != f16 or b.dtype != f16 or (out is not None and out.dtype != f16):
        return "the NPU multiplies in float16, so it takes float16 operands and a float16 result"
    if len(a.shape) != 2 or len(b.shape) != 2:
        return "the NPU product requires two matrices"
    (m, k), n = a.shape, b.shape[1]
    if m < LANE or min(n, k) < 1 or max(n, k) > EXTENT or n % LANE or k % LANE:
        return f"the NPU needs at least {LANE} rows and widths divisible by {LANE} up to {EXTENT}, got {(m, n, k)}"
    return None


def matmul(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, rows: int | None = None, stream: Stream | None = None
) -> Matrix:
    """`out = a @ b` for float16 matrices: the engine takes the first `rows` rows of the result, in place in the three
    buffers, and MPS the rest at the same time on `stream` (the current one). `rows` is a multiple of `LANE` up to
    `min(a.shape[0], EXTENT)`. MPS can handle a longer or unaligned suffix. The default uses the share from
    `rows_of` and raises `Declined` where the GPU alone is as fast. When the engine finishes, the GPU's rows are queued
    on the stream, as any kernel is. `out` is made when none is given."""
    return prepare(a, b, out, rows=rows, stream=stream)()


def prepare(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, rows: int | None = None, stream: Stream | None = None
) -> Callable[[], Matrix]:
    """What `matmul` does for these matrices with the program loaded, the surfaces made and the GPU's share prepared:
    the call it returns takes no argument, runs the product and returns `out`."""
    if reason := refusal(a, b, out):
        raise Declined(reason)
    stream = product_stream(a, b, out, stream)
    if (queue := metal_stream(stream)) is None:
        raise Declined(f"the engine shares a product with a Metal queue, and a {type(stream).__name__} has none")
    if out is None:
        out = a.device._empty(f16, a.shape[0], b.shape[1])
    (m, k), n = a.shape, b.shape[1]
    taken = rows_of(m, n, k) if rows is None else rows
    if rows is None and not taken:
        raise Declined(
            f"the GPU alone is as fast for a product of {(m, n, k)}: a program costs the NPU "
            f"{NPU_LATENCY * 1e3:.1f} ms whatever its size"
        )
    limit = min(m, EXTENT)
    if not 0 < taken <= limit or taken % LANE:
        raise Declined(f"the engine takes whole rows of {LANE} up to {limit}, not {taken}")
    try:
        loaded = programs.get((taken, k, n), lambda: matmul_mil(taken, k, n))
    except Compilation as refused:
        raise Declined(f"the daemon refused the product of {(m, n, k)}: {refused}") from None
    ports = loaded.bind({"a": surface_of(a), "b": surface_of(b)}, {"c": surface_of(out)})
    gpu = mps.prepare(a, b, out, first=taken, stream=stream) if taken < m else None
    result = out

    def run() -> Matrix:
        stream.record().wait()
        if gpu is not None:
            gpu()
            queue.flush()
        try:
            loaded.evaluate(*ports)
        except Compilation as refused:
            raise Declined(f"the daemon refused the product of {(m, n, k)}: {refused}") from None
        stream.produced((result,))
        stream.keep(a, b, result)
        return result

    return run


# what the engine takes of a graph (krn.lib.graph_ir): its products, element-wise operations and activations, a softmax
# and a transpose, probed one by one against NumPy on the M4 Pro (2026-11-30): a reduction leaves a vector too small to
# stand on a page, which the engine cannot read, and a division was not verified
GRAPH_OPERATIONS = frozenset(
    {
        "input",
        "matmul",
        "add",
        "sub",
        "mul",
        "bias",
        "relu",
        "sigmoid",
        "tanh",
        "exp",
        "gelu",
        "silu",
        "softmax",
        "transpose",
    }
)


def _graph_type(shape: tuple[int, ...]) -> str:
    """The MIL tensor type of a vector or a matrix of float16, which the engine reads with a leading axis of 1."""
    return f"tensor<fp16, {[1, *([1] if len(shape) == 1 else []), *shape]}>".replace("'", "")


def graph_mil(program: Net) -> str:
    """The MIL of `program` as one function whose arguments are its inputs and whose results are its outputs, or
    `Declined` naming the first operation, type or shape the engine does not take."""
    lines: list[str] = []
    for op in program.ops:
        name, own = f"v{op.id}", _graph_type(op.shape)
        operands = [f"v{each}" for each in op.inputs]
        if op.name not in GRAPH_OPERATIONS:
            raise Declined(f"the engine has no program for the operation {op.name} of a graph")
        if op.dtype is not f16:
            raise Declined(f"the engine multiplies in float16, and this graph is {op.dtype.__name__}")
        if any(extent % LANE or extent > EXTENT for extent in op.shape):
            raise Declined(f"the engine takes extents up to {EXTENT} in whole rows of {LANE}, and this is {op.shape}")
        label = f'[name=string("{name}")]'
        match op.name:
            case "input":
                continue
            case "matmul":
                lines += [
                    f'        bool tx{op.id} = const()[name=string("tx{op.id}"), val=bool(false)];',
                    f'        bool ty{op.id} = const()[name=string("ty{op.id}"), val=bool(false)];',
                    f"        {own} {name} = matmul(transpose_x=tx{op.id}, transpose_y=ty{op.id}, "
                    f"x={operands[0]}, y={operands[1]}){label};",
                ]
            case "add" | "sub" | "mul" | "bias":
                call = "add" if op.name == "bias" else op.name
                lines.append(f"        {own} {name} = {call}(x={operands[0]}, y={operands[1]}){label};")
            case "relu" | "sigmoid" | "tanh" | "exp":
                lines.append(f"        {own} {name} = {op.name}(x={operands[0]}){label};")
            case "gelu":
                lines.append(f'        {own} {name} = gelu(x={operands[0]}, mode=string("EXACT")){label};')
            case "silu":
                lines += [
                    f'        {own} s{op.id} = sigmoid(x={operands[0]})[name=string("s{op.id}")];',
                    f"        {own} {name} = mul(x={operands[0]}, y=s{op.id}){label};",
                ]
            case "softmax":
                lines += [
                    f'        int32 ax{op.id} = const()[name=string("ax{op.id}"), val=int32({(op.axis or 0) + 1})];',
                    f"        {own} {name} = softmax(x={operands[0]}, axis=ax{op.id}){label};",
                ]
            case "transpose":
                lines += [
                    f'        tensor<int32, [3]> pm{op.id} = const()[name=string("pm{op.id}"), '
                    "val=tensor<int32, [3]>([0, 2, 1])];",
                    f"        {own} {name} = transpose(x={operands[0]}, perm=pm{op.id}){label};",
                ]
    arguments = ", ".join(f"{_graph_type(program.ops[id].shape)} v{id}" for id in program.inputs)
    results = ", ".join(f"v{id}" for id in program.outputs)
    return (
        ane.MIL_HEADER
        + f"    func main<ios18>({arguments}) {{\n"
        + "\n".join(lines)
        + f"\n    }} -> ({results});\n}}\n"
    )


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
    mil = graph_mil(program)
    surfaces = [surface_of(each) for each in tensors]
    try:
        loaded = programs.get(("graph", program.key), lambda: mil)
    except Compilation as refused:
        raise Declined(f"the daemon refused the graph: {refused}") from None
    count = len(program.inputs)
    outputs = tensors[count:]
    ports = loaded.bind(
        {f"v{id}": surface for id, surface in zip(program.inputs, surfaces[:count], strict=True)},
        {f"v{id}": surface for id, surface in zip(program.outputs, surfaces[count:], strict=True)},
    )

    def run() -> None:
        stream.record().wait()
        try:
            loaded.evaluate(*ports)
        except Compilation as refused:
            raise Declined(f"the daemon refused the graph: {refused}") from None
        stream.produced(outputs)
        stream.keep(*tensors)

    return run
