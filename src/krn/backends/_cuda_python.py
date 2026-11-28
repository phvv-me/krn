"""The cuda-python backend: the NVVM IR that `krn._internals.nvvm` prints, compiled by libNVVM and nvJitLink,
and launched on the caller's CUDA stream through `cuda.core`.

It admits the NVIDIA targets from sm_80 up. A kernel the printer does not print yet is refused by the printer's
explained error, at admission. Its libNVVM numerics come from the kernel's contract (`numeric_flags`), so the cubin
cache key names the flags the cubin was built with. This module imports anywhere: `cuda.core` ships for Linux only, so
the device stack is imported once `available()` has found it.
"""

import ctypes
import logging
import re
import struct
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import fields, is_dataclass, replace
from fractions import Fraction
from functools import cache, lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

import numpy as np

from .. import debug
from .._internals.artifacts import ArtifactIdentity
from .._internals.budget import SPECIALIZATIONS
from .._internals.cuda.cubins import Cubins
from .._internals.cuda.disassembler import listing, nvdisasm, tool_version
from .._internals.cuda.failure import FailureBuffer
from .._internals.cuda.native_compiler import Build
from .._internals.cuda.toolchain import route
from .._internals.dataclass import value
from .._internals.launch import il_path
from .._internals.nvvm.flags import DEBUG_INFO, LINEINFO, NO_OPTIMIZATION, libnvvm_flags
from .._internals.nvvm.kernel_printer import KernelPrinter
from .._internals.passes import PASSES
from ..compiler import boundary
from ..compiler.admission import target_refusal
from ..compiler.contract import Contraction, NumericContract
from ..compiler.ir import Breakpoint, Intrinsic, ParamType, Slot, StructType, TensorType, slots
from ..compiler.numerics import check as check_numerics
from ..compiler.numerics import expressions
from ..compiler.plan import plan
from ..compiler.validity import walk
from ..errors import CaptureError, LaunchOrigin, PlacementError, Span, TargetError
from ..exceptions.device_trap import refuse_without_debugger
from ..exceptions.program import ProgramErrors
from ..facts.targets import NV, Feature, Target, all_targets
from ..frontend.geometry import MAX_CLUSTER, Blocks, Items, Tiles
from ..profile import launches
from ..profile.enums import SpanKind
from ..profile.launches import marked
from ..profile.trace import FunctionFacts
from ..runtime.compile_options import Opt
from ..runtime.cuda_launch import FORMATS, LaunchTensor, Number, Value, flatten
from ..runtime.launcher import Launcher, current_origin
from ..runtime.settings import current_settings
from ..types.numbers.scalar import Scalar
from .backend import Backend, refuse_compile_setting, refuse_other_arch
from .lanes import admit_lanes
from .lowered import Lowered, launch_digest
from .prepared import Prepared
from .staged import Staged

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from .._internals.cuda.core_stack import CoreStack
    from .._internals.cuda.native_compiler import Build
    from .._internals.cuda.native_kernel import Argument, NativeKernel
    from .._internals.il import Kernel as IlKernel
    from .._internals.nvvm.module import Module
    from ..compiler.dtypes import Dtype
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from ..frontend.kernel import Kernel
    from ..runtime.api import Device, Event, HostArgument, Launch, Stream

MIN_SM = 80
NV_EXTRA = ("cuda-core", "cuda-bindings", "cuda-pathfinder", "nvidia-nvjitlink", "nvidia-nvvm")  # krn[nvidia]
_BUILDS: dict[str, Build] = {}  # process-wide, by lowered key: one compile per key, whatever device launches it
_CUDA_TYPES: dict[type, bool] = {}  # whether each stream type a launch was given speaks the CUDA stream protocol
CTYPES: dict[str, Callable[..., Argument]] = {
    "?": ctypes.c_bool,
    "b": ctypes.c_int8,
    "B": ctypes.c_uint8,
    "h": ctypes.c_int16,
    "H": ctypes.c_uint16,
    "i": ctypes.c_int32,
    "I": ctypes.c_uint32,
    "q": ctypes.c_int64,
    "Q": ctypes.c_uint64,
    "f": ctypes.c_float,
    "d": ctypes.c_double,
}


@runtime_checkable
class CudaStream(Protocol):
    """A stream that speaks the CUDA stream protocol: its version and its CUstream handle. `cuda.core`, torch and this
    runtime's streams all implement it, so the backend reads the handle without knowing which one made the stream."""

    def __cuda_stream__(self) -> tuple[int, int]: ...


@value
class Program:
    """A compiled kernel, independent of any device: its cubin and the facts a launch reads beside it. Each device loads
    the cubin into its own context (`ContextDevice.load`)."""

    key: str
    cubin: bytes
    kernel: IrKernel
    traps: tuple[Span, ...]  # the breakpoint sites a device fault of its launches names
    dynamic_shared: int  # the extern shared bytes a launch requests beyond the static arrays


class ContextDevice(ABC):
    """A device whose CUDA context holds the programs a cuda-python launch runs. The backend has no device state: each
    device loads a program once and keeps it, and raises its dynamic shared limit once, so one backend instance serves
    every device."""

    @abstractmethod
    def load(self, program: Program) -> NativeKernel:
        """The kernel of `program` in this device's context, loaded on the first call for its key."""

    @abstractmethod
    def opt_in(self, program: Program, nbytes: int) -> None:
        """Raise the dynamic shared limit of `program` on this device to `nbytes`, once for its key."""


@value
class Encoded(Staged):
    """One launch as the driver takes it: the loaded function, its grid (None for an empty one, which queues no work),
    the threads of a block, the cluster shape, the dynamic shared bytes, the C value of each parameter, the breakpoint
    sites a fault names and the positions of the arguments the kernel writes.

    A kernel that can fail has `errors`: each start takes a fresh error buffer after the parameters and reads it back,
    and a failure names the launch being run, or the `origin` the launch was encoded under when it is started again
    outside a launcher."""

    name: str
    arch: str
    native: NativeKernel
    grid: tuple[int, int, int] | None
    threads: int
    cluster: tuple[int, int, int] | None
    shared: int
    parameters: tuple[Argument, ...]
    traps: tuple[Span, ...]
    written: tuple[int, ...]
    abi: tuple[tuple[str, ParamType], ...] = ()  # the parameters, which a rebound launch encodes again
    errors: ProgramErrors | None = None
    origin: Callable[[], LaunchOrigin] | None = None
    # a prepared launch's slot for the error buffer's address, last among `parameters`, written at each start
    failure: ctypes.c_uint64 | None = None

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        """Queue the launch, in its span while a profiling session collects them."""
        if (grid := self.grid) is not None:  # CUDA rejects an empty grid, and an empty launch has no work to queue
            handle = _handle(stream)
            if launches.session is None:
                self._enqueue(stream, handle, grid)
            else:
                native, threads, shared = self.native, self.threads, self.shared

                def facts() -> FunctionFacts:
                    return _function_facts(native, stream, threads, shared)

                with marked(self.name, self.arch, id(stream), lambda: handle, facts=facts):
                    self._enqueue(stream, handle, grid)
        stream.note_traps(self.name, self.traps)
        stream.produced(arguments[index] for index in self.written)
        stream.keep_launch(self.name, tuple(arguments))  # the tensors live as long as the launch reads them

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        self.start(stream, arguments)
        return stream.record()

    def _enqueue(self, stream: Stream, handle: int, grid: tuple[int, int, int]) -> None:
        """Launch on the stream of `handle`, with a fresh error buffer when the kernel can fail."""
        core, parameters = core_stack().stream(handle), self.parameters
        if self.errors is None:
            self.native.launch(core, grid, self.threads, self.shared, parameters, cluster=self.cluster)
            return
        if core.capturing:
            raise TargetError(f"graph capture of {self.name}", self.arch, CAPTURED_ERRORS, CAPTURED_ERRORS_INSTEAD)
        failures = FailureBuffer(core, self.errors, current_settings().errors.capacity)
        if self.failure is None:
            parameters = (*parameters, ctypes.c_uint64(failures.address))
        else:  # the tuple stays the one the kernel packed, so nothing is packed again
            self.failure.value = failures.address
        self.native.launch(core, grid, self.threads, self.shared, parameters, cluster=self.cluster)
        stream.expect(failures.read(current_origin() or self.origin))

    def prepare(self) -> Prepared | None:
        """The launch with a slot of its own for each tensor's pointer, which each start writes in place."""
        if (pointers := _pointers(self.abi)) is None:
            return None
        places = (place for place, (_, kind) in enumerate(self.abi) if isinstance(kind, TensorType))
        parameters, slots = list(self.parameters), []
        for place, at in zip(places, pointers, strict=True):
            parameters[at] = slot = ctypes.c_uint64(0)
            slots.append((place, slot))
        if (failure := None if self.errors is None else ctypes.c_uint64(0)) is not None:
            parameters.append(failure)
        return PreparedLaunch(replace(self, parameters=tuple(parameters), failure=failure), tuple(slots))

    def rebound(self, arguments: Sequence[HostArgument]) -> Encoded:
        """The launch encoded for `arguments`, tensors of the views it was encoded for: each tensor's shape, strides
        and offset are the same values, so only its pointer is replaced, unless a struct holds a tensor."""
        if (pointers := _pointers(self.abi)) is None:
            return replace(self, parameters=_c_arguments(self.abi, arguments))
        parameters = list(self.parameters)
        tensors = (
            argument
            for (_, kind), argument in zip(self.abi, arguments, strict=True)
            if isinstance(kind, TensorType) and isinstance(argument, LaunchTensor)
        )
        for at, tensor in zip(pointers, tensors, strict=True):
            parameters[at] = ctypes.c_uint64(tensor.pointer)
        return replace(self, parameters=tuple(parameters))


class PreparedLaunch(Prepared):
    """A CUDA launch whose tensor pointers are written into slots it owns, so its tuple of C values stays the one the
    kernel packed, and nothing is packed or encoded again. The slots are written and launched under one lock, since a
    launch reads them when it is queued."""

    def __init__(self, encoded: Encoded, slots: tuple[tuple[int, ctypes.c_uint64], ...]) -> None:
        super().__init__(encoded.errors)
        self._encoded, self._slots, self._lock = encoded, slots, threading.Lock()

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> PinnedLaunch | None:
        """The launch held to `arguments` on `stream`, in C values of its own that hold their pointers.

        A start of this launch writes its own slots, never these. None for a launch that takes a fresh error buffer
        each start, runs in clusters or queues no work."""
        encoded = self._encoded
        if encoded.errors is not None or encoded.cluster is not None or (grid := encoded.grid) is None:
            return None
        values = list(encoded.parameters)
        for place, slot in self._slots:
            if not isinstance(tensor := arguments[place], LaunchTensor):
                return None
            values[next(at for at, held in enumerate(values) if held is slot)] = ctypes.c_uint64(tensor.pointer)
        stream.note_traps(encoded.name, encoded.traps)
        launch = encoded.native.pinned(
            core_stack().stream(_handle(stream)), (grid, encoded.threads, encoded.shared), values
        )
        return PinnedLaunch(launch, stream, encoded, self)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        with self._lock:
            for place, slot in self._slots:
                if not isinstance(tensor := arguments[place], LaunchTensor):
                    raise TypeError(f"{self._encoded.name}: argument {place} is not a device tensor, as when prepared")
                slot.value = tensor.pointer
            self._encoded.start(stream, arguments)


class PinnedLaunch:
    """A prepared launch held to one call's tensors on one stream (`PreparedLaunch.pin`), queued by one driver call.

    Like a start, it makes the stream the producer of what the kernel writes and holds the tensors until the launch
    completes. While a profiling session collects launches it starts the prepared launch instead, in its span."""

    __slots__ = ("_launch", "_name", "_prepared", "_stream", "_written")

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        if launches.session is not None:
            self._prepared.start(self._stream, arguments)
            return
        self._launch()
        self._stream.produced(map(arguments.__getitem__, self._written))
        self._stream.keep_launch(self._name, arguments)

    def __init__(self, launch: Callable[[], None], stream: Stream, encoded: Encoded, prepared: Prepared) -> None:
        self._launch, self._stream, self._prepared = launch, stream, prepared
        self._name, self._written = encoded.name, encoded.written


@lru_cache(maxsize=SPECIALIZATIONS)
def _pointers(abi: tuple[tuple[str, ParamType], ...]) -> tuple[int, ...] | None:
    """The place of each tensor parameter's pointer among a launch's C values, or None when a struct holds a tensor."""
    positions, at = [], 0
    for name, kind in abi:
        if isinstance(kind, TensorType):
            positions.append(at)
        elif isinstance(kind, StructType) and _holds_tensor(kind):
            return None
        at += len(_slots(name, kind))
    return tuple(positions)


def _holds_tensor(kind: StructType) -> bool:
    """Whether a struct holds a tensor among its fields, at any depth."""
    return any(
        isinstance(field, TensorType) or (isinstance(field, StructType) and _holds_tensor(field))
        for _, field in kind.fields
    )


class CudaPythonBackend(Backend):
    """Compiles each lowered kernel once per key, independent of the device, and launches it on the stream of whichever
    device the stream belongs to. Its state is the program of each compiled key, which no device owns, and the module
    each context printed last, so admission and lowering of one plan print once."""

    name = "cuda-python"
    makes = frozenset(
        {debug.Artifact.IR, debug.Artifact.SOURCE, debug.Artifact.PTX, debug.Artifact.CUBIN, debug.Artifact.SASS}
    )
    source_suffix = "ll"

    def __init__(self) -> None:
        self._programs: dict[str, Program] = {}  # by lowered key: one program per key, whatever device launches it
        self._programs_lock = threading.Lock()
        # the last print of each context, held per thread or task so concurrent plans never share one slot
        self._held_module: ContextVar[tuple[IrKernel, int, Module] | None] = ContextVar(
            "cuda_python_held_module", default=None
        )

    def unavailable_reason(self) -> str | None:
        if missing := missing_distributions():
            return (
                f"{', '.join(missing)} not installed, so no NVIDIA device is reachable: install the nvidia extra, "
                "krn[nvidia], which ships for Linux only"
            )
        if core_stack().devices() == 0:
            return "no NVIDIA device is visible to this process"
        return None

    def targets(self) -> frozenset[Target]:
        return frozenset(t for t in all_targets() if isinstance(t, NV) and t.sm >= MIN_SM)

    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        """Cross the passes every backend crosses (a barrier every thread of its group reaches), and check the features,
        instructions and shared bytes the target lacks. What a printer cannot print yet is refused where the kernel is
        printed, `lower` or `lower_legal`, which a build runs next, before compilation."""
        if (refusal := target_refusal(boundary.lower(kernel, target, PASSES).kernel, target)) is not None:
            raise refusal.error()
        check_numerics(kernel, target)  # the numeric settings a device refuses are refused here
        _refuse_clusters(kernel, target, geometry)
        threads = plan(kernel, geometry, target).threads
        admit_lanes(kernel, threads, target)

    def lower(self, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        return self._lowered(kernel, target, geometry, lambda threads: self._module(kernel, threads))

    def lower_legal(self, legal: IlKernel, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        return self._lowered(
            kernel,
            target,
            geometry,
            lambda threads: il_path.printed(legal, target, threads, lineinfo=True, debug=_debug_build(kernel)),
        )

    def _lowered(
        self, kernel: IrKernel, target: Target, geometry: Geometry, printed: Callable[[int], Module]
    ) -> Lowered:
        """The lowered kernel of the module `printed` gives for the threads of this launch."""
        refuse_other_arch(kernel, target)
        _refuse_std_and_march(target)
        threads = plan(kernel, geometry, target).threads
        module = printed(threads)
        options = (
            *numeric_flags(target.arch, kernel.contract),
            *_native_options(kernel),
            *optimization_flags(target, debug=_debug_build(kernel)),
        )
        return Lowered(
            kernel=kernel,
            target=target,
            text=module.text(),
            options=options,
            threads=threads,
            digest=launch_digest(kernel),
            dynamic_shared=module.dynamic_shared,
            decisions=module.decisions,
        )

    def decisions(self, lowered: Lowered) -> tuple[tuple[str, str, str], ...]:
        return (
            ("route", "nvvm", "the NVVM IR text is compiled by libNVVM through cuda.core"),
            (
                "threads",
                str(lowered.threads),
                "threads per block the text was printed for, 0 when no block size shapes it",
            ),
            (
                "shared",
                f"{_static_shared_bytes(lowered.text)} bytes",
                "static shared memory the printed module declares",
            ),
            *lowered.decisions,
        )

    def compile(self, lowered: Lowered) -> Lowered:
        self._program(lowered)
        return lowered

    def _program(self, lowered: Lowered) -> Program:
        """The program of a lowered kernel, compiled and registered on the first call for its key and kept after. Every
        launch takes its program here, so a program the table has dropped is compiled again from the lowered text."""
        with self._programs_lock:
            if (program := self._programs.get(lowered.key)) is None:
                program = self._programs[lowered.key] = Program(
                    key=lowered.key,
                    cubin=self._build(lowered).cubin,
                    kernel=lowered.kernel,
                    traps=breakpoint_sites(lowered.kernel),
                    dynamic_shared=lowered.dynamic_shared,
                )
            return program

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        """The PTX, cubin and SASS of the build the launch uses. SASS finds its tool before the compile, so a missing
        nvdisasm refuses SASS without a libNVVM compile; PTX and the cubin asked alone never need it."""
        tool = nvdisasm(lowered.target.arch) if debug.Artifact.SASS in kinds else None
        with self._programs_lock:
            build = self._build(lowered, sass=tool)
        made: dict[debug.Artifact, str | bytes] = {
            debug.Artifact.PTX: build.ptx,
            debug.Artifact.CUBIN: build.cubin,
        }
        if build.sass is not None:
            made[debug.Artifact.SASS] = build.sass.text
        return {kind: made[kind] for kind in kinds if kind in made}

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        program = self._program(lowered)
        kernel, shared = program.kernel, program.dynamic_shared
        refuse_without_debugger(program.traps, lowered.target.arch)  # before the stream admits or enqueues anything
        stream.admit(lowered.kernel.name, tuple(arguments))  # refused before enqueue once the stream is quarantined
        if (encoded := self._encoded(program, lowered, arguments, geometry, stream)) is not None:
            return encoded.submit(stream, tuple(arguments))
        device = _context_device(stream)
        native = device.load(program)
        if shared:  # before the occupancy reads below, which size the launch to the dynamic bytes it asks
            device.opt_in(program, shared)
        planned = plan(kernel, geometry, lowered.target)
        x, y, z = planned.grid
        threads = planned.threads
        if kernel.cooperative:
            x, y, z, threads = self._resident(native, kernel, (x, y, z, threads), shared, geometry, stream)
        if 0 not in (x, y, z):  # CUDA rejects an empty grid, and an empty launch has no work to queue
            with marked(
                lowered.kernel.name,
                lowered.target.arch,
                id(stream),
                lambda: _handle(stream),
                facts=lambda: _function_facts(native, stream, threads, shared),
            ):
                self._enqueue(
                    native,
                    kernel,
                    (x, y, z),
                    threads,
                    _cluster_shape(geometry),
                    shared,
                    arguments,
                    stream,
                    lowered.target.arch,
                )
        stream.note_traps(lowered.kernel.name, program.traps)
        written = {path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}
        stream.produced(argument for (name, _), argument in zip(kernel.abi, arguments, strict=True) if name in written)
        stream.keep_launch(
            lowered.kernel.name, tuple(arguments)
        )  # the struct's tensors live as long as the launch reads them
        return stream.record()

    def stage(
        self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream
    ) -> Encoded | None:
        program = self._program(lowered)
        refuse_without_debugger(program.traps, lowered.target.arch)
        return self._encoded(program, lowered, arguments, geometry, stream)

    def _encoded(
        self,
        program: Program,
        lowered: Lowered,
        arguments: Sequence[HostArgument],
        geometry: Geometry,
        stream: Stream,
    ) -> Encoded | None:
        """The launch as the driver takes it, for a kernel that reads nothing back.

        A kernel with an error buffer takes a fresh one at each start. A cooperative one takes a zeroed workspace and
        the grid the device holds then, so it is not encoded once."""
        kernel, shared = program.kernel, program.dynamic_shared
        if kernel.cooperative:
            return None
        device = _context_device(stream)
        native = device.load(program)
        if shared:  # before any occupancy read, which sizes the launch to the dynamic bytes it asks
            device.opt_in(program, shared)
        planned = plan(kernel, geometry, lowered.target)
        x, y, z = planned.grid
        threads = planned.threads
        written = {path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}
        return Encoded(
            name=kernel.name,
            arch=lowered.target.arch,
            native=native,
            grid=None if 0 in (x, y, z) else (x, y, z),
            threads=threads,
            cluster=_cluster_shape(geometry),
            shared=shared,
            parameters=_c_arguments(kernel.abi, arguments),
            traps=program.traps,
            written=tuple(index for index, (name, _) in enumerate(kernel.abi) if name in written),
            abi=kernel.abi,
            errors=kernel.errors,
            origin=current_origin(),
        )

    def _module(self, kernel: IrKernel, threads: int) -> Module:
        """The module of `_printed`, held for the kernel of the last call in this context: admission and lowering of one
        plan share it, so a plan prints once."""
        held = self._held_module.get()
        if held is not None and held[0] is kernel and held[1] == threads:
            return held[2]
        module = _printed(kernel, threads)
        self._held_module.set((kernel, threads, module))
        return module

    def _resident(
        self,
        native: NativeKernel,
        kernel: IrKernel,
        grid: tuple[int, int, int, int],
        shared: int,
        geometry: Geometry,
        stream: Stream,
    ) -> tuple[int, int, int, int]:
        """The grid a cooperative launch runs on the stream's device, every block resident at once: an inferred grid
        shrinks to the blocks the device holds, and an explicit one is refused by name before the driver sees it."""
        if (ordinal := stream.device.ordinal) is None:
            raise TypeError(f"{kernel.name} is cooperative, and {stream.device.adapter.name} has no CUDA ordinal")
        device = stream.device.adapter.name
        capacity = native.resident_blocks(grid[3], shared) * core_stack().device(ordinal).multiprocessors
        inferred = isinstance(geometry.blocks if isinstance(geometry, Tiles) else geometry, Items)
        resized, note = _cooperative_grid(kernel.name, device, grid, capacity, inferred)
        if note is not None:
            log.info(note)
        return resized

    def _enqueue(
        self,
        native: NativeKernel,
        kernel: IrKernel,
        grid: tuple[int, int, int],
        threads: int,
        cluster: tuple[int, int, int] | None,
        shared_bytes: int,
        arguments: Sequence[HostArgument],
        stream: Stream,
        target: str,
    ) -> None:
        """One kernel launch on `stream`, in the clusters of `cluster` when one is given. A kernel that can fail takes
        its error buffer's pointer after its ABI parameters, and a cooperative one takes the grid barrier's workspace
        after that, zeroed before the launch and freed on the stream behind it. The stream expects the error buffer
        before the marker that the launch returns. The zeroing and the readback are krn's own copies, each an internal
        span inside the launch's, so its device records carry their own external ids."""
        core = core_stack().stream(_handle(stream))
        if kernel.errors is not None and core.capturing:
            raise TargetError(
                f"graph capture of {kernel.name}",
                target,
                CAPTURED_ERRORS,
                CAPTURED_ERRORS_INSTEAD,
            )
        parameters: list[Argument] = list(_c_arguments(kernel.abi, arguments))
        failures = None
        if kernel.errors is not None:
            failures = FailureBuffer(core, kernel.errors, current_settings().errors.capacity)  # mapped: no memset
            parameters.append(ctypes.c_uint64(failures.address))
        workspace = None
        if kernel.cooperative:
            workspace = core.allocate(GRID_WORKSPACE_BYTES)
            with marked(
                f"workspace {kernel.name}",
                target,
                id(stream),
                lambda: _handle(stream),
                kind=SpanKind.MEMSET,
                nbytes=GRID_WORKSPACE_BYTES,
                internal=True,
                launch=kernel.name,
            ):
                core.zero(workspace, GRID_WORKSPACE_BYTES)
            parameters.append(ctypes.c_uint64(workspace))
        native.launch(
            core, grid, threads, shared_bytes, tuple(parameters), cooperative=kernel.cooperative, cluster=cluster
        )
        if workspace is not None:
            core.free(workspace)  # stream ordered: the release runs after the launch that reads the workspace
        if failures is not None:
            with marked(
                f"readback {kernel.name}",
                target,
                id(stream),
                lambda: _handle(stream),
                kind=SpanKind.D2H,
                nbytes=failures.layout.nbytes,
                internal=True,
                launch=kernel.name,
            ):
                pending = failures.read(current_origin())
            stream.expect(pending)  # the launch's origin, which a failure carries

    def launcher[**P, R, S, **Q](
        self,
        device: Device,
        kernel: Kernel[P, R, S, Q],
        launch: Launch | None = None,
        configuration: DataclassInstance | None = None,
        type_arguments: Mapping[str, Dtype] | None = None,
    ) -> Launcher[P]:
        if missing := missing_distributions():
            raise TargetError(
                "the cuda-python backend",
                f"{device.target.arch} ({device.adapter.name})",
                f"{', '.join(missing)} not installed",
                "install the nvidia extra, krn[nvidia] (mb dep install --env krn). CUDA runs only through the NVVM "
                "route, which has no fallback here, so this launch is refused",
            )
        return super().launcher(device, kernel, launch, configuration, type_arguments)

    def _build(self, lowered: Lowered, *, sass: Path | None = None) -> Build:
        """The build of the lowered text, held in process memory by its stack and key, so a launch on any device and an
        inspection of one kernel share one compile with or without a cache directory. Below that, the cache directory's
        record of this identity, else a fresh compile. With `sass`, the tool derives the cubin's SASS once and the entry
        is stored again, so a later hit has it. The printed text carries every semantic of the kernel, so the identity
        needs no snapshot."""
        identity = ArtifactIdentity(
            route=route(lowered.target.arch),
            flags=(*lowered.options, f"threads={lowered.threads}"),
            semantic="",
            source_digest=ArtifactIdentity.digest_of(lowered.text),
        )
        directory = current_settings().cache.kept
        cubins = None if directory is None else Cubins(directory / "cuda-python", current_settings().cache.disk_bytes)
        key = lowered.key
        build = _BUILDS.get(key)
        if build is None:
            build = None if cubins is None else cubins.load(identity)
            if build is None:
                compiler = core_stack().compiler(lowered.target.arch)
                build = compiler.build(
                    lowered.text,
                    lowered.options,
                    lineinfo=True,
                    debug=DEBUG_INFO in lowered.options,
                )
                if cubins is not None:
                    cubins.save(identity, build)
        if sass is not None and (build.sass is None or build.sass.tool != tool_version(sass)):
            build = replace(build, sass=listing(build.cubin, sass, lowered.target.arch))
            if cubins is not None:
                cubins.save(identity, build)
        _remember(key, build)
        return build


def _printed(kernel: IrKernel, threads: int) -> Module:
    """The module the backend compiles: its line tables, and the device debug form when the kernel has a breakpoint."""
    return KernelPrinter.module(kernel, threads, lineinfo=True, debug=_debug_build(kernel))


def breakpoint_sites(kernel: IrKernel) -> tuple[Span, ...]:
    """The source spans of the kernel's `breakpoint()` statements, which a device fault of its launches names."""
    return tuple(statement.span for statement in walk(kernel.body) if isinstance(statement, Breakpoint))


def _debug_build(kernel: IrKernel) -> bool:
    """Whether the kernel holds `breakpoint()`, so its build keeps the device debug form: the variable records, -g and
    no optimization. Derived from the IR, so the printed text and the options both say it."""
    return bool(breakpoint_sites(kernel))


def _native_options(kernel: IrKernel) -> tuple[str, ...]:
    """The libNVVM options of a build: line tables always, and for a kernel with a breakpoint the full debug information
    at no optimization. They join the cache key, so the two builds are apart."""
    return (LINEINFO, DEBUG_INFO, NO_OPTIMIZATION) if _debug_build(kernel) else (LINEINFO,)


NVVM_LEVELS = {Opt.O0: 0, Opt.O1: 1, Opt.O2: 2, Opt.O3: 3}  # the -opt=<n> levels libNVVM takes


def optimization_flags(target: Target, *, debug: bool) -> tuple[str, ...]:
    """The libNVVM level `compile.cuda.opt` names, as `-opt=<n>`, and none when it is unset. libNVVM takes 0 to 3
    only, so size and fast-compile are refused by name. A build with debug information is `-g`, which libNVVM takes
    only at
    `-opt=0`: the level must be 0 there, which the build already passes, so no second flag is added."""
    if (opt := current_settings().compile.cuda.opt) is None:
        return ()
    if (level := NVVM_LEVELS.get(opt)) is None:
        raise TargetError(
            f"compile.cuda.opt={opt.value!r}",
            target.arch,
            "libNVVM takes the optimization levels 0 to 3, and has no size or fast-compile level",
            "set compile.cuda.opt to 0, 1, 2 or 3, or leave it unset",
        )
    if debug and level != 0:
        raise TargetError(
            f"compile.cuda.opt={opt.value!r} with debug information",
            target.arch,
            "a kernel with a breakpoint is built with -g, which libNVVM takes only at -opt=0",
            "set compile.cuda.opt to 0, or leave it unset for the kernel with the breakpoint",
        )
    return () if debug else (f"-opt={level}",)


def _refuse_std_and_march(target: Target) -> None:
    """Refuse `compile.cuda.std`, which libNVVM has no flag for: krn compiles NVVM IR, which has no C++ dialect. The
    `march` setting names libNVVM's `-arch`, which krn already takes from the device, so it accepts that
    architecture."""
    cuda = current_settings().compile.cuda
    refuse_compile_setting(
        "cuda",
        "std",
        cuda.std,
        target,
        "libNVVM compiles NVVM IR, which has no language standard",
        "leave compile.cuda.std unset",
    )
    if cuda.march is not None and cuda.march != target.arch:
        raise TargetError(
            f"compile.cuda.march={cuda.march!r}",
            target.arch,
            f"libNVVM's -arch is this device's own architecture, {target.arch}, which the build compiles for",
            f"set compile.cuda.march to {target.arch!r} or leave it unset",
        )


def numeric_flags(arch: str, contract: NumericContract) -> tuple[str, ...]:
    """The libNVVM options of a kernel on `arch`, from its contract: a multiply and an add fuse only where the contract
    permits it, and the denormals and the precise division and square root every CUDA compile keeps are fixed."""
    return libnvvm_flags(
        arch, fma=contract.contraction is not Contraction.NONE, ftz=False, prec_div=True, prec_sqrt=True
    )


_SHARED_GLOBAL = re.compile(r"addrspace\(3\) global \[(\d+) x (\w+)\]")
_ELEMENT_BYTES = {"i8": 1, "i16": 2, "half": 2, "bfloat": 2, "i32": 4, "float": 4, "i64": 8, "double": 8}


def _static_shared_bytes(text: str) -> int:
    """The bytes of the static shared memory a printed module declares, one `addrspace(3)` global per array."""
    return sum(int(count) * _ELEMENT_BYTES[element] for count, element in _SHARED_GLOBAL.findall(text))


CAPTURED_ERRORS = "its error buffer is read back after the launch, and a graph has no marker to settle that read"
CAPTURED_ERRORS_INSTEAD = "launch the kernel outside the graph, which settles its errors at the next sync"
GRID_WORKSPACE_BYTES = 8  # the grid barrier's u32 arrival count and generation, which every cooperative launch zeroes
CLUSTER_NAMES = ("cluster.", "dsmem.")  # the intrinsics of a thread block cluster, which a cluster launch alone runs


def _cooperative_grid(
    name: str, device: str, geometry: tuple[int, int, int, int], capacity: int, capped: bool
) -> tuple[tuple[int, int, int, int], str | None]:
    """The grid a cooperative launch may use and the note of any cap, or a refusal that says what the device lacks.

    A cooperative launch needs every block resident at once, and `capacity` counts the blocks the device holds at once.
    An inferred grid (`capped`) shrinks to that capacity, since a grid-stride loop covers the items the blocks leave. An
    explicit grid is refused instead, because shrinking it would change which blocks run. A zero capacity is refused
    too: a grid of nothing would enqueue no work and report no error.
    """
    x, y, z, threads = geometry
    blocks = x * y * z
    if blocks <= capacity:
        return geometry, None
    if capacity == 0:
        raise ValueError(
            f"{name} calls grid.sync(), and no block of {threads} threads fits a multiprocessor of {device}, so its "
            "occupancy is zero; use fewer threads per block or less shared memory"
        )
    if capped:
        return (capacity, 1, 1, threads), f"inferred grid {x} capped at resident capacity {capacity}"
    raise ValueError(
        f"{name} calls grid.sync() and needs all {blocks} blocks of {threads} threads resident at once, but {device} "
        f"holds {capacity} at once; launch at most {capacity} blocks, for example Blocks({capacity}, threads={threads})"
    )


def _cluster_shape(geometry: Geometry) -> tuple[int, int, int] | None:
    """The cluster shape a launch states with `Blocks(..., cluster=)`, None for a launch without one."""
    return geometry.cluster if isinstance(geometry, Blocks) else None


def _refuse_clusters(kernel: IrKernel, target: Target, geometry: Geometry) -> None:
    """Refuse a cluster launch the target cannot run, and a kernel that reads cluster ranks or shared memory under a
    launch with no cluster shape: its blocks run together only in the shape the launch states."""
    shape = _cluster_shape(geometry)
    if shape is not None and not target.has(Feature.CLUSTERS):
        raise TargetError(
            "a cluster launch",
            target.arch,
            "the blocks of a cluster run together, which this target does not do",
            "launch without cluster=, or use a target with thread block clusters (sm_90a and later)",
        )
    if shape is None and _uses_clusters(kernel):
        raise CaptureError(
            kernel.span,
            "a kernel that reads cluster ranks or shared memory runs only in a cluster launch, and this launch has no "
            "cluster shape: pass Blocks(..., cluster=(x, y, z)) with the shape the kernel was written for, each axis "
            f"1 to {MAX_CLUSTER} blocks",
        )


def _uses_clusters(kernel: IrKernel) -> bool:
    """Whether the body reads a cluster's ranks or shared memory, or waits on its barrier."""
    return any(isinstance(found, Intrinsic) and found.name.startswith(CLUSTER_NAMES) for found in expressions(kernel))


@cache
def missing_distributions() -> tuple[str, ...]:
    """The distributions of the `nvidia` extra this process lacks, in the extra's order. Read from the installed
    metadata, so a refusal names what to install before any compiler module is imported."""
    return tuple(name for name in NV_EXTRA if not _installed(name))


def _installed(name: str) -> bool:
    try:
        version(name)
    except PackageNotFoundError:
        return False
    return True


def core_stack() -> type[CoreStack]:
    """The `cuda.core` stack, which the runtime and this backend share. Imported here, not at module top, because
    `cuda.core` is installed on Linux only."""
    from .._internals.cuda.cuda_core_stack import CUDACoreStack

    return CUDACoreStack


def _remember(key: str, build: Build) -> None:
    """Hold `build` as the newest entry under `key`, dropping the oldest entries past `SPECIALIZATIONS`."""
    _BUILDS.pop(key, None)
    _BUILDS[key] = build
    while len(_BUILDS) > SPECIALIZATIONS:
        del _BUILDS[next(iter(_BUILDS))]


def _handle(stream: Stream) -> int:
    if not _speaks_cuda(stream):
        raise TypeError(f"the cuda-python backend launches on a CUDA stream, not {type(stream).__name__}")
    return stream.__cuda_stream__()[1]


def _speaks_cuda(stream: Stream) -> TypeGuard[CudaStream]:
    """Whether a stream speaks the CUDA stream protocol.

    It is asked once a stream type, since a launch asks on every call and the protocol's isinstance walks its
    members."""
    kind = type(stream)
    if (speaks := _CUDA_TYPES.get(kind)) is None:
        speaks = _CUDA_TYPES[kind] = issubclass(kind, CudaStream)
    return speaks


def _function_facts(native: NativeKernel, stream: Stream, block: int, shared: int) -> FunctionFacts:
    """The launched function's spill bytes and theoretical occupancy on the stream's card, at this launch's geometry."""
    if (ordinal := stream.device.ordinal) is None:
        raise TypeError(f"{stream.device.adapter.name} has no CUDA ordinal, so its kernel has no occupancy")
    return FunctionFacts(
        local_bytes=native.local_bytes(ordinal), occupancy_pct=native.occupancy(ordinal, block, shared)
    )


def _context_device(stream: Stream) -> ContextDevice:
    """The device a stream belongs to, as the context that holds the programs a cuda-python launch runs."""
    if not isinstance(stream.device, ContextDevice):
        raise TypeError(f"the cuda-python backend launches on a CUDA device, not {type(stream.device).__name__}")
    return stream.device


@lru_cache(maxsize=SPECIALIZATIONS)
def _slots(name: str, kind: ParamType) -> tuple[Slot, ...]:
    """The C fields of one parameter. A compiled kernel's ABI is fixed, so each launch reads the same fields."""
    return tuple(slots(name, kind))


def _c_arguments(abi: Sequence[tuple[str, ParamType]], arguments: Sequence[HostArgument]) -> tuple[Argument, ...]:
    """The C values of one launch in the ABI's order: each parameter's fields as `flatten` yields them, as ctypes."""
    return tuple(
        _c_value(slot, number)
        for (name, kind), argument in zip(abi, arguments, strict=True)
        for slot, number in zip(_slots(name, kind), flatten(name, kind, _value(argument)), strict=True)
    )


def _value(argument: HostArgument) -> Value:
    """The value one argument passes: a number or device tensor as it is, a struct as its fields by name. A dataclass
    struct (a library's configuration or sparse layout) reads as the mapping of its fields."""
    match argument:
        case np.generic():
            return argument.item()
        case Scalar():
            return argument.value
        case LaunchTensor() | int() | float() | complex() | Fraction():
            return argument
        case np.ndarray():
            raise PlacementError(
                "a cuda-python launch got a NumPy array, which is host memory the card cannot read",
                "copy it to the card with krn.tensor(x, device=device) and pass the device tensor it returns",
            )
        case Mapping():
            return {name: _value(part) for name, part in argument.items()}
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            return {field.name: _value(getattr(argument, field.name)) for field in fields(argument)}
    raise TypeError(f"a cuda-python launch takes device tensors, numbers and structs, not {type(argument).__name__}")


def _c_value(slot: Slot, number: Number) -> Argument:
    """One field as the kernel reads it: a pointer, a 64-bit extent, stride or offset, or the scalar in its own type."""
    match slot.role:
        case "ptr":
            return ctypes.c_uint64(int(number))
        case "scalar":
            return _c_scalar(slot.dtype, number)
    return ctypes.c_int64(int(number))


def _c_scalar(dtype: Dtype, number: Number) -> Argument:
    """One scalar in its C type. ctypes wraps an integer that does not fit, so the range is checked here, and a type
    with no launch format is refused by name."""
    if (fmt := FORMATS.get(dtype)) is None:
        raise TargetError(
            f"a {dtype} scalar argument",
            "the cuda-python backend",
            f"the launch has no C format for {dtype}",
            "pass a scalar of a type with a launch format, such as f32 or i64, and convert it inside the kernel",
        )
    if dtype.is_int and not dtype.fits(number):
        raise OverflowError(f"{number} does not fit {dtype}, the type of its parameter: pass a value in its range")
    if fmt == "e":  # half: the kernel reads the 16 bits of the value
        return ctypes.c_uint16(struct.unpack("<H", struct.pack("<e", number))[0])
    return CTYPES[fmt](number)


cuda_python = CudaPythonBackend()
