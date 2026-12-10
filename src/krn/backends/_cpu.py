import ctypes
import struct
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cached_property
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .. import debug
from .._internals import jit
from .._internals.dataclass import value
from .._internals.nvvm.module import CHUNK, GRID
from .._internals.passes import PASSES
from ..compiler import boundary
from ..compiler.admission import target_refusal
from ..compiler.ir import Binary, Breakpoint, Math, Select, Unary, slots
from ..compiler.numerics import check as check_numerics
from ..compiler.numerics import expressions
from ..compiler.plan import CPU_WORKERS, plan
from ..compiler.space import loops
from ..compiler.validity import walk
from ..errors import HardwareError, TargetError
from ..exceptions.program import PendingLaunch
from ..facts.targets import CPU, Target
from ..frontend.geometry import Items
from ..hw.system import System
from ..runtime import cpu_graph
from ..runtime.compile_options import Opt
from ..runtime.completion import Joined
from ..runtime.cuda_launch import FORMATS, LaunchTensor, flatten
from ..runtime.fan_out import ENTRY, fan_out
from ..runtime.launcher import current_origin
from ..runtime.settings import current_settings
from .backend import Backend, refuse_cluster_launch, refuse_compile_setting, refuse_other_arch
from .compiling import Compiling
from .lanes import admit_lanes, value_of
from .lowered import Lowered, launch_digest
from .pinned import Pinned, pointers
from .prepared import Prepared
from .staged import Staged

if TYPE_CHECKING:
    from llvmlite.binding import ExecutionEngine

    from .._internals.nvvm.module import Module
    from ..compiler.ir import Kernel as IrKernel
    from ..compiler.ir import ParamType, Slot
    from ..frontend.geometry import Geometry
    from ..runtime.api import Device, Event, Graph, HostArgument, Stream

type CType = type[
    ctypes.c_bool
    | ctypes.c_uint8
    | ctypes.c_uint16
    | ctypes.c_uint32
    | ctypes.c_uint64
    | ctypes.c_int8
    | ctypes.c_int16
    | ctypes.c_int32
    | ctypes.c_int64
    | ctypes.c_float
    | ctypes.c_double
    | ctypes.c_void_p
]

CTYPES: dict[str, CType] = {
    "?": ctypes.c_bool,
    "B": ctypes.c_uint8,
    "H": ctypes.c_uint16,
    "I": ctypes.c_uint32,
    "Q": ctypes.c_uint64,
    "b": ctypes.c_int8,
    "h": ctypes.c_int16,
    "i": ctypes.c_int32,
    "q": ctypes.c_int64,
    "f": ctypes.c_float,
    "d": ctypes.c_double,
}
GEOMETRY = (ctypes.c_int32,) * 6 + (ctypes.c_int64, ctypes.c_int64)
WORDS: dict[CType, str] = {
    ctypes.c_bool: "?7x",
    ctypes.c_uint8: "B7x",
    ctypes.c_uint16: "H6x",
    ctypes.c_uint32: "I4x",
    ctypes.c_uint64: "Q",
    ctypes.c_int8: "b7x",
    ctypes.c_int16: "h6x",
    ctypes.c_int32: "i4x",
    ctypes.c_int64: "q",
    ctypes.c_float: "f4x",
    ctypes.c_double: "d",
    ctypes.c_void_p: "Q",
}
ADDRESS = struct.Struct("<Q")
CHUNKS_PER_WORKER = 4
CHUNK_ITEMS = 1 << 13
ITEM_ARITHMETIC = 11
MATH_ARITHMETIC = 8


class Program:
    """A compiled kernel, independent of any device: the engine that holds its code, its grid entry with the C types of
    that entry's arguments, which a graph records, and its chunk entry, which a launch calls with the address of its
    frame. The frames of quiet launches wait for the next launch."""

    @cached_property
    def looped(self) -> bool:
        """Whether an item runs a loop of its own, so it walks many elements."""
        return loops(self.kernel)

    @cached_property
    def weight(self) -> int:
        """The elements one item of the kernel's `items` loop is worth to a chunk, at least 1.

        It is the arithmetic the body holds, a math function counted as `MATH_ARITHMETIC` operations, in units of the
        `ITEM_ARITHMETIC` an item that adds two elements holds with its indexing: a gamma of 266 operations and 45
        functions is worth 56."""
        work = sum(
            MATH_ARITHMETIC if isinstance(found, Math) else isinstance(found, Binary | Unary | Select)
            for found in expressions(self.kernel)
        )
        return max(1, work // ITEM_ARITHMETIC)

    def __init__(self, lowered: Lowered, engine: ExecutionEngine, argtypes: tuple[CType, ...]) -> None:
        self.key = lowered.key
        self.kernel = lowered.kernel
        self.engine = engine
        self.address = engine.get_function_address(lowered.kernel.name + GRID)
        self.argtypes = (*argtypes, *GEOMETRY)
        self.chunk_address = engine.get_function_address(lowered.kernel.name + CHUNK)
        self.chunk = ENTRY(self.chunk_address)
        self.words = struct.Struct("<" + "".join(WORDS[kind] for kind in self.argtypes))
        self.errors_at = 8 * (len(argtypes) - 1)
        self.frames: deque[Frame] = deque()

    def frame(self) -> Frame:
        """The frame for one launch, kept from a quiet launch or new.

        A kept frame serves when its error buffer has the current capacity."""
        capacity = 0 if self.kernel.errors is None else current_settings().errors.capacity
        try:
            frame = self.frames.pop()
        except IndexError:
            return Frame(self, capacity)
        return frame if frame.capacity == capacity else Frame(self, capacity)


class Frame:
    """The words one launch passes the chunk entry (`Program.words`), with the error buffer of a kernel that can fail,
    whose address is the word after the arguments and whose header counts the failures. A launch that fails nothing
    leaves the buffer as it was, so the frame serves the next launch, rewritten only for other words."""

    __slots__ = ("address", "capacity", "header", "memory", "packed", "words")

    def __init__(self, program: Program, capacity: int) -> None:
        errors = program.kernel.errors
        self.words = ctypes.create_string_buffer(program.words.size)
        self.address, self.capacity, self.packed = ctypes.addressof(self.words), capacity, b""
        self.memory = np.zeros(0, dtype=np.uint8) if errors is None else errors.buffer(capacity).zeros()
        self.header = ctypes.c_uint64.from_buffer(self.memory) if errors is not None else ctypes.c_uint64()
        if errors is not None:
            ADDRESS.pack_into(self.words, program.errors_at, self.memory.ctypes.data)

    def load(self, packed: bytes, program: Program) -> None:
        """Write the words of a launch unless the frame holds them, keeping this frame's error buffer."""
        if packed is self.packed:
            return
        ctypes.memmove(self.address, packed, len(packed))
        if program.kernel.errors is not None:
            ADDRESS.pack_into(self.words, program.errors_at, self.memory.ctypes.data)
        self.packed = packed


@value
class Called(Staged):
    """One launch as the CPU runs it: the program, its grid and block, the blocks one chunk runs (`_step`), the native
    words of the arguments it was encoded for, and the names of the arguments it writes."""

    program: Program
    arch: str
    geometry: tuple[int, int, int, int]
    step: int
    natives: tuple[int | float, ...]
    written: frozenset[str]

    @cached_property
    def chunks(self) -> int:
        x, y, z, _ = self.geometry
        return -(-x * y * z // self.step)

    @cached_property
    def packed(self) -> bytes:
        """The frame's words, in `Program.words` order.

        They are the arguments, a zero where a frame writes its error buffer's address, the grid and block, then the
        blocks of a chunk and of the grid."""
        x, y, z, threads = self.geometry
        errors = () if self.program.kernel.errors is None else (0,)
        return self.program.words.pack(*self.natives, *errors, x, y, z, threads, 1, 1, self.step, x * y * z)

    def _execute(self, stream: Stream, packed: bytes) -> None:
        """Run each chunk of blocks in a frame of the words `packed`, kept for the next launch if none fails."""
        program, frame = self.program, self.program.frame()
        frame.load(packed, program)
        if self.chunks == 1:
            program.chunk(frame.address, 0)
        else:
            fan_out()(program.chunk_address, frame.address, self.chunks)
        if (errors := program.kernel.errors) is not None and frame.header.value:
            stream.expect(PendingLaunch(errors=errors, memory=frame.memory, origin=current_origin()))
        else:
            program.frames.append(frame)

    def _produced(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        abi = self.program.kernel.abi
        stream.produced(argument for (name, _), argument in zip(abi, arguments, strict=True) if name in self.written)
        stream.keep_launch(self.program.kernel.name, tuple(arguments))

    def _record(self, recording: cpu_graph.Recording, arguments: Sequence[HostArgument], packed: bytes) -> None:
        """Append the launch of the words `packed` to `recording`, with its own error buffer if it can fail."""
        natives, pending = [*self.program.words.unpack(packed)[: len(self.natives)]], None
        if (errors := self.program.kernel.errors) is not None:
            memory = errors.buffer(current_settings().errors.capacity).zeros()
            pending = PendingLaunch(errors=errors, memory=memory, origin=current_origin())
            natives.append(memory.ctypes.data)
        x, y, z, _ = self.geometry
        values = (*natives, *self.geometry, 1, 1, 0, x * y * z)
        recording.append(self.program, values, arguments, self.written, pending)

    def _run(self, stream: Stream, arguments: Sequence[HostArgument], packed: bytes) -> bool:
        """Whether the launch of the words `packed` ran: one a graph records joins it and runs nothing yet."""
        if (recording := cpu_graph.active.get()) is not None and recording.stream is not stream:
            raise TargetError(
                self.program.kernel.name,
                self.arch,
                "the launch left its graph's recording stream",
                "capture a single stream",
            )
        if 0 in self.geometry:
            return recording is None
        if recording is not None:
            self._record(recording, arguments, packed)
            return False
        self._execute(stream, packed)
        return True

    def prepare(self) -> Prepared:
        return PreparedCall(self)

    def rebound(self, arguments: Sequence[HostArgument]) -> Called:
        return replace(self, natives=tuple(_natives(self.program.kernel.abi, arguments)))

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        self.started(stream, arguments, self.packed)

    def started(self, stream: Stream, arguments: Sequence[HostArgument], packed: bytes) -> None:
        """Start the launch from the words `packed`, which a launch pinned to other tensors writes for them."""
        if self._run(stream, arguments, packed):
            self._produced(stream, arguments)

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        if not self._run(stream, arguments, self.packed):
            return Joined(())
        self._produced(stream, arguments)
        return stream.record()


class PreparedCall(Prepared):
    """A CPU launch queued for other tensors of the views it was encoded for, with their words in place of its own."""

    def __init__(self, called: Called) -> None:
        super().__init__(called.program.kernel.errors)
        self._called = called

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> PinnedCall:
        return PinnedCall(self._called.rebound(arguments), stream)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        self._called.rebound(arguments).start(stream, arguments)


class PinnedCall(Pinned):
    """A CPU launch held to one call's tensors on one stream (`PreparedCall.pin`), whose words it packed once: held to
    other tensors of the same views, it writes their addresses alone into its words, each word 8 bytes (`WORDS`)."""

    __slots__ = ("_called", "_offsets", "_packed", "_stream")

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        self._called.started(self._stream, arguments, self._packed)

    def __init__(self, called: Called, stream: Stream) -> None:
        self._called, self._stream, self._packed = called, stream, called.packed
        self._offsets = tuple((place, 8 * at) for place, at in pointers(called.program.kernel.abi))

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        words = bytearray(self._packed)
        for place, offset in self._offsets:
            if isinstance(tensor := arguments[place], LaunchTensor):
                ADDRESS.pack_into(words, offset, tensor.pointer)
        self._packed = bytes(words)  # a new object, so a frame holding the old words loads these

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Always: a host call takes any address."""
        return True


class CPUBackend(Compiling[Program]):
    """Lowers each kernel to the host's LLVM IR once per key, JIT-compiles it, and calls the entry of each launch on the
    calling thread. Its state is the program of each key, which no device owns."""

    name = "cpu"
    source_suffix = "ll"
    makes = Backend.makes | {debug.Artifact.ASSEMBLY}

    def unavailable_reason(self) -> str | None:
        if not jit.available():
            return "llvmlite is not installed, so the CPU backend cannot compile kernels: install krn[cpu]"
        try:
            _ = System().cpu_target
        except HardwareError as error:
            return f"this machine has no CPU row: {error}"
        return None

    def may_admit(self, target: Target) -> bool:
        return isinstance(target, CPU)

    def targets(self) -> frozenset[Target]:
        """The host's own row, which the CPU table gives this machine's architecture and CPU features."""
        try:
            return frozenset({System().cpu_target})
        except HardwareError:
            return frozenset()

    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        if (refusal := target_refusal(boundary.lower(kernel, target, PASSES).kernel, target)) is not None:
            raise refusal.error()
        check_numerics(kernel, target)
        refuse_cluster_launch(geometry, target, self.name)
        threads = plan(kernel, geometry, target).threads
        admit_lanes(kernel, threads, target)
        _refuse_breakpoints(kernel, target)
        _argument_types(kernel)

    def _lowered(
        self, kernel: IrKernel, target: Target, geometry: Geometry, printed: Callable[[int], Module]
    ) -> Lowered:
        """The lowered kernel of the module `printed` gives for the threads of this launch."""
        refuse_other_arch(kernel, target)
        level = _level(target)
        _refuse_std_and_march(target)
        threads = plan(kernel, geometry, target).threads
        module = printed(threads)
        if module.dynamic_shared:
            raise TargetError(
                f"{module.dynamic_shared} bytes of dynamic shared memory for {kernel.name}",
                target.arch,
                "the cpu backend binds no dynamic shared memory yet",
                "declare the shared arrays statically, so the printer sizes them in the text",
            )
        return Lowered(
            kernel=kernel,
            target=target,
            text=module.text(),
            options=(f"{LEVEL_OPTION}{level}",),
            threads=threads,
            digest=launch_digest(kernel),
            decisions=module.decisions,
        )

    def decisions(self, lowered: Lowered) -> tuple[tuple[str, str, str], ...]:
        return (
            ("route", "llvmlite", "the host LLVM IR is JIT-compiled in process and called through ctypes"),
            ("threads", str(lowered.threads), "threads per block, run one after another in each chunk of blocks"),
            *lowered.decisions,
        )

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        stream.admit(lowered.kernel.name, tuple(arguments))
        return self.stage(lowered, arguments, geometry, stream).submit(stream, arguments)

    def stage(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Called:
        """The launch of these arguments, encoded once.

        A call of the same arguments runs it again without planning its grid or reading its tensors' words anew."""
        program = self._program(lowered)
        kernel = program.kernel
        walked = _walked(program, arguments, geometry.count) if isinstance(geometry, Items) else 1
        planned = plan(kernel, geometry, lowered.target, walked=walked)
        launched = (*planned.grid, planned.threads)
        return Called(
            program=program,
            arch=lowered.target.arch,
            geometry=launched,
            step=_step(program, launched, planned.items, arguments),
            natives=tuple(_natives(kernel.abi, arguments)),
            written=frozenset({path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}),
        )

    def graph[**P](self, device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        return cpu_graph.capture(device, fn, *args, **kwargs)

    def _built(self, lowered: Lowered) -> Program:
        """The program of a lowered kernel, JIT-compiled."""
        argtypes = _argument_types(lowered.kernel)
        engine = jit.compile(
            lowered.text, lowered.kernel.name + GRID, len(argtypes) + len(GEOMETRY), _optimization(lowered)
        )
        return Program(lowered, engine, argtypes)

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        """The native assembly of the build the launch uses, after the pipeline its level names, when `kinds` asks."""
        if debug.Artifact.ASSEMBLY not in kinds:
            return {}
        return {debug.Artifact.ASSEMBLY: jit.assembly(lowered.text, _optimization(lowered))}


LEVEL_OPTION = "cpu.opt="
CPU_LEVELS = {Opt.O0: 0, Opt.O1: 1, Opt.O2: 2, Opt.O3: 3}


def _level(target: Target) -> int:
    """The speed level `compile.cpu.opt` names: 0 to 3 are llvmlite's speed levels. Unset, it is the level the code
    generator always ran at, so the IR pipeline runs at that level too."""
    if (opt := current_settings().compile.cpu.opt) is None:
        return jit.OPTIMIZATION
    if (level := CPU_LEVELS.get(opt)) is None:
        raise TargetError(
            f"compile.cpu.opt={opt.value!r}",
            target.arch,
            "llvmlite's pipeline takes the speed levels 0 to 3, and has no size or fast-compile level",
            "set compile.cpu.opt to 0, 1, 2 or 3, or leave it unset",
        )
    return level


def _refuse_std_and_march(target: Target) -> None:
    """Refuse `compile.cpu.std`, which llvmlite has no flag for, and check `compile.cpu.march`."""
    cpu = current_settings().compile.cpu
    refuse_compile_setting(
        "cpu",
        "std",
        cpu.std,
        target,
        "llvmlite compiles LLVM IR, which has no language standard",
        "leave compile.cpu.std unset",
    )
    if cpu.march is None:
        return
    host_cpu = jit.host().cpu
    if cpu.march not in ("native", host_cpu):
        raise TargetError(
            f"compile.cpu.march={cpu.march!r}",
            target.arch,
            f"the JIT generates code for this host's CPU, {host_cpu}, and runs it in this process, so another CPU's "
            "instructions could fault here",
            "set compile.cpu.march to 'native' or leave it unset",
        )


def _optimization(lowered: Lowered) -> int | None:
    """The speed level the lowering recorded in its options, None when no level was set."""
    return next(
        (int(option.removeprefix(LEVEL_OPTION)) for option in lowered.options if option.startswith(LEVEL_OPTION)), None
    )


def _argument_types(kernel: IrKernel) -> tuple[CType, ...]:
    """The C type of each slot of the kernel's arguments, in the order the printer declares them."""
    types = tuple(_ctype(slot) for name, kind in kernel.abi for slot in slots(name, kind))
    return types if kernel.errors is None else (*types, ctypes.c_void_p)


def _ctype(slot: Slot) -> CType:
    if slot.role == "ptr":
        return ctypes.c_void_p
    if slot.role != "scalar":
        return ctypes.c_int64
    if (fmt := FORMATS.get(slot.dtype)) is None or fmt not in CTYPES:
        raise TargetError(
            f"a {slot.dtype} scalar argument",
            "the cpu backend",
            "the host call passes no C type for this format, so the value would be read as another one",
            "pass a scalar of a type with a C form, such as f32, f64 or an integer, and convert it inside the kernel",
        )
    return CTYPES[fmt]


def _natives(abi: Sequence[tuple[str, ParamType]], arguments: Sequence[HostArgument]) -> list[int | float]:
    """The values of the arguments in the order the entry takes them: a tensor's pointer, shape, strides and offset, and
    each number as it is."""
    values = [value_of(argument) for argument in arguments]
    return [number for (name, kind), part in zip(abi, values, strict=True) for number in flatten(name, kind, part)]


def _step(program: Program, geometry: tuple[int, int, int, int], items: int, arguments: Sequence[HostArgument]) -> int:
    """The blocks one chunk of a launch runs.

    A worker takes `CHUNKS_PER_WORKER` chunks of the grid, and a chunk of an `items` loop walks at least `CHUNK_ITEMS`
    elements, since a fan-out costs more than a smaller chunk's work, and a launch whose whole work is less than the
    chunks its fan-out pays for (`FanOut.least`) is one chunk. The work decides, not the chunks: a kernel that can
    fail keeps blocks of 256 threads, and 3 such blocks of an argmax over 100 elements an item ran as one chunk under
    a rule of 4 chunks (2026-12-08). An item counts as the elements its arithmetic is worth (`Program.weight`), and
    an item that reads a tile (a column it sums) or runs a `for` loop of its own as those it walks, taken as the
    elements of the largest tensor among `arguments` an item: 10,000 items that each summed 100 elements ran as two
    chunks, and so did 10,000 gammas (2026-12-07). Only an `items` loop counts a block's work: a tile kernel's block
    of one thread walks its whole tile, and a block without the loop runs whatever its body does, so such a grid is
    spread over the workers alone (a 512 square matmul ran on one core of 20, 2026-12-06)."""
    x, y, z, threads = geometry
    blocks = x * y * z
    spread = -(-blocks // (CPU_WORKERS * CHUNKS_PER_WORKER))
    if not any(axis.strided for axis in program.kernel.space):
        return spread
    walked = threads * items * program.weight * _walked(program, arguments, blocks * threads * items)
    return blocks if blocks * walked < fan_out().least * CHUNK_ITEMS else max(-(-CHUNK_ITEMS // walked), spread)


def _walked(program: Program, arguments: Sequence[HostArgument], count: int) -> int:
    """The elements one of the `count` items of a launch walks.

    One, or where an item reads a tile or runs a loop of its own, the elements of the largest tensor among
    `arguments` an item."""
    if not (program.kernel.tiled or program.looped):
        return 1
    elements = max((prod(each.view.shape) for each in arguments if isinstance(each, LaunchTensor)), default=0)
    return max(1, elements // max(1, count))


def _refuse_breakpoints(kernel: IrKernel, target: Target) -> None:
    """Refuse the first `breakpoint()` of a kernel, at its line: the CPU backend has no device debugger to stop."""
    for statement in walk(kernel.body):
        if isinstance(statement, Breakpoint):
            raise TargetError(
                f"breakpoint() in {kernel.name}",
                target.arch,
                "the cpu backend has no device debugger, so a breakpoint would not stop",
                "remove the breakpoint, or set PYTHONBREAKPOINT=0 to skip it",
                span=statement.span,
            )


cpu = CPUBackend()
