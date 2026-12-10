import ctypes
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING

from .. import debug
from .._internals import jit
from .._internals.nvvm.module import GRID
from .._internals.passes import PASSES
from ..compiler import boundary
from ..compiler.admission import target_refusal
from ..compiler.ir import Breakpoint, slots
from ..compiler.numerics import check as check_numerics
from ..compiler.plan import CPU_WORKERS, plan
from ..compiler.validity import walk
from ..errors import HardwareError, TargetError
from ..exceptions.program import PendingLaunch, ProgramErrors
from ..facts.targets import CPU, Target
from ..hw.system import System
from ..runtime import cpu_graph
from ..runtime.compile_options import Opt
from ..runtime.completion import Joined
from ..runtime.cuda_launch import FORMATS, flatten
from ..runtime.launcher import current_origin
from ..runtime.settings import current_settings
from .backend import Backend, refuse_cluster_launch, refuse_compile_setting, refuse_other_arch
from .compiling import Compiling
from .lanes import admit_lanes, value_of
from .lowered import Lowered, launch_digest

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
CHUNKS_PER_WORKER = 4
_POOL = ThreadPoolExecutor(max_workers=CPU_WORKERS, thread_name_prefix="krn-cpu")


def _run_blocks(program: Program, natives: list[int | float], geometry: tuple[int, int, int, int]) -> None:
    """Run every block of the grid, each block once, and wait for all of them. The blocks split into chunks over the
    pool, and each chunk's call allocates its own block-shared arrays, so no two chunks share one."""
    x, y, z, threads = geometry
    blocks = x * y * z
    if blocks == 1 or CPU_WORKERS == 1:
        program.entry(*natives, x, y, z, threads, 1, 1, 0, blocks)
        return
    step = -(-blocks // (CPU_WORKERS * CHUNKS_PER_WORKER))
    futures: list[Future[None]] = []
    try:
        for low in range(0, blocks, step):
            futures.append(_POOL.submit(program.entry, *natives, x, y, z, threads, 1, 1, low, min(low + step, blocks)))
        for future in futures:
            future.result()
    finally:
        for future in futures:
            future.cancel()
        interrupted = False
        while True:
            try:
                wait(futures)
            except KeyboardInterrupt:
                interrupted = True
            else:
                break
        if interrupted:
            raise KeyboardInterrupt


class Program:
    """A compiled kernel, independent of any device: the engine that holds its code, the entry it names, and the ctypes
    call that passes its arguments in order."""

    def __init__(self, lowered: Lowered, engine: ExecutionEngine, argtypes: tuple[CType, ...]) -> None:
        self.key = lowered.key
        self.kernel = lowered.kernel
        self.engine = engine
        self.address = engine.get_function_address(lowered.kernel.name + GRID)
        self.argtypes = (*argtypes, *GEOMETRY)
        self.entry = ctypes.CFUNCTYPE(None, *self.argtypes)(self.address)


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
            ("threads", str(lowered.threads), "threads per block, run one after another on the calling thread"),
            *lowered.decisions,
        )

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        program = self._program(lowered)
        kernel = program.kernel
        stream.admit(kernel.name, tuple(arguments))
        planned = plan(kernel, geometry, lowered.target)
        x, y, z = planned.grid
        threads = planned.threads
        written = {path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}
        recording = cpu_graph.active.get()
        if recording is not None and recording.stream is not stream:
            raise TargetError(
                kernel.name,
                lowered.target.arch,
                "the launch left its graph's recording stream",
                "capture a single stream",
            )
        if 0 not in (x, y, z, threads):
            pending = None if kernel.errors is None else self._pending(kernel.errors)
            natives = _natives(kernel.abi, arguments)
            if pending is not None:
                natives.append(pending.memory.ctypes.data)
            if recording is not None:
                values = (*natives, x, y, z, threads, 1, 1, 0, x * y * z)
                recording.append(program, values, arguments, written, pending)
                return Joined(())
            _run_blocks(program, natives, (x, y, z, threads))
            if pending is not None:
                stream.expect(pending)
        elif recording is not None:
            return Joined(())
        stream.produced(argument for (name, _), argument in zip(kernel.abi, arguments, strict=True) if name in written)
        stream.keep_launch(kernel.name, tuple(arguments))
        return stream.record()

    def graph[**P](self, device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        return cpu_graph.capture(device, fn, *args, **kwargs)

    @staticmethod
    def _pending(errors: ProgramErrors) -> PendingLaunch:
        """One launch of a kernel that can fail, with a zeroed error buffer of the current capacity."""
        memory = errors.buffer(current_settings().errors.capacity).zeros()
        return PendingLaunch(errors=errors, memory=memory, origin=current_origin())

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
