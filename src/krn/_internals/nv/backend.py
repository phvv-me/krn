import ctypes
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cache, lru_cache
from importlib.metadata import PackageNotFoundError, version
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

from ... import debug
from ...backends.backend import Backend, refuse_compile_setting
from ...backends.compiling import Compiling, breakpoint_sites
from ...backends.lowered import Lowered
from ...backends.pinned import Pinned, pointers
from ...backends.prepared import Prepared
from ...backends.staged import Staged
from ...compiler.contract import Contraction, NumericContract
from ...compiler.ir import ParamType, StructType, slots
from ...compiler.plan import plan
from ...constants import SPECIALIZATIONS
from ...errors import LaunchOrigin, Span, TargetError
from ...exceptions.device_trap import refuse_without_debugger
from ...exceptions.program import ProgramErrors
from ...facts.targets import NV, Target
from ...frontend.geometry import Blocks, Items, Tiles
from ...profile import launches
from ...profile.enums import SpanKind
from ...profile.launches import marked
from ...profile.trace import FunctionFacts
from ...runtime.compile_options import Opt
from ...runtime.launch_arguments import LaunchTensor
from ...runtime.launcher import Launcher, current_origin
from ...runtime.settings import current_settings
from ..artifacts import ArtifactIdentity
from ..c_arguments import ALIGNMENT, Argument, c_arguments, placed
from ..dataclass import value
from ..il.llvm.flags import DEBUG_INFO, LINEINFO, NO_OPTIMIZATION, libnvvm_flags
from .cubins import Cubins
from .disassembler import listing, nvdisasm, tool_version
from .failure import FailureBuffer, HeldFailures
from .native_compiler import Build
from .toolchain import route

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ...compiler.dtypes import Dtype
    from ...compiler.ir import Kernel as IrKernel
    from ...frontend.geometry import Geometry
    from ...frontend.kernel import Kernel
    from ...runtime.api import Device, Event, HostArgument, Launch, Stream
    from .core.cuda_stack import CUDACoreStack
    from .core.kernel import CoreKernel
    from .core.stream import CoreStream

MIN_SM = 80
CROWDED = "crowded"
NV_EXTRA = ("cuda-core", "cuda-bindings", "cuda-pathfinder", "nvidia-nvjitlink", "nvidia-nvvm")
_BUILDS: dict[str, Build] = {}
_CUDA_TYPES: dict[type, bool] = {}
_address = attrgetter("pointer")


@runtime_checkable
class CudaStream(Protocol):
    """A stream that speaks the CUDA stream protocol: its version and its CUstream handle. `cuda.core`, torch and this
    runtime's streams all implement it, so the backend reads the handle without knowing which one made the stream."""

    def __cuda_stream__(self) -> tuple[int, int]: ...


@value
class Program:
    """A compiled kernel, independent of any device: its cubin and the facts a launch reads beside it. Each device loads
    the cubin into its own context (`ContextDevice.load`). `held` is the blocks a multiprocessor holds of a starved
    link at once, past which a launch takes the kernel's crowded link (`NVBackend._crowded`), and 0 for a
    link that is not starved."""

    key: str
    cubin: bytes
    kernel: IrKernel
    traps: tuple[Span, ...]
    dynamic_shared: int
    held: int = 0


class ContextDevice(ABC):
    """A device whose CUDA context holds the programs an nv launch runs."""

    multiprocessors: int

    @abstractmethod
    def load(self, program: Program, threads: int) -> CoreKernel:
        """Load the selected link and check its resources for this block size."""


@value
class Encoded(Staged):
    """One launch as the driver takes it: the loaded function, its grid (None for an empty one, which queues no work),
    the threads of a block, the cluster shape, the dynamic shared bytes, the C value of each parameter, the breakpoint
    sites a fault names and the positions of the arguments the kernel writes."""

    name: str
    arch: str
    native: CoreKernel
    grid: tuple[int, int, int] | None
    threads: int
    cluster: tuple[int, int, int] | None
    shared: int
    parameters: tuple[Argument, ...]
    traps: tuple[Span, ...]
    written: tuple[int, ...]
    abi: tuple[tuple[str, ParamType], ...] = ()
    errors: ProgramErrors | None = None
    origin: Callable[[], LaunchOrigin] | None = None
    failure: ctypes.c_uint64 | None = None
    placed: bool = True

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        """Queue the launch, in its span while a profiling session collects them."""
        if (grid := self.grid) is not None:
            handle = _handle(stream)
            if launches.session is None:
                self._enqueue(stream, handle, grid)
            else:
                native, threads, shared = self.native, self.threads, self.shared

                def facts() -> FunctionFacts:
                    return _function_facts(native, stream.device, threads, shared)

                with marked(self.name, self.arch, id(stream), lambda: handle, facts=facts):
                    self._enqueue(stream, handle, grid)
        stream.note_traps(self.name, self.traps)
        stream.produced(arguments[index] for index in self.written)
        stream.keep_launch(self.name, tuple(arguments))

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
        else:
            self.failure.value = failures.address
        self.native.launch(core, grid, self.threads, self.shared, parameters, cluster=self.cluster)
        stream.expect(failures.read(current_origin() or self.origin))

    def prepare(self) -> Prepared | None:
        """The launch with a slot of its own for each tensor argument's pointer, which each start writes in place. A
        struct's tensors keep the pointers they were encoded with: a call takes a prepared launch only with the very
        struct it was encoded for. None for a launch of storage that is not `placed`, whose offsets are its own."""
        if not self.placed:
            return None
        parameters, slots = list(self.parameters), []
        for place, at in pointers(self.abi):
            parameters[at] = slot = ctypes.c_uint64(0)
            slots.append((place, slot))
        if (failure := None if self.errors is None else ctypes.c_uint64(0)) is not None:
            parameters.append(failure)
        return PreparedLaunch(replace(self, parameters=tuple(parameters), failure=failure), tuple(slots))

    def rebound(self, arguments: Sequence[HostArgument]) -> Encoded:
        """The launch encoded for `arguments`, tensors of the views it was encoded for: each tensor's shape, strides
        and offset are the same values, so only its pointer is replaced, unless a struct holds a tensor or some storage,
        here or there, is not `placed`."""
        if _holds_tensor(self.abi) or not (self.placed and placed(arguments)):
            whole = c_arguments(self.abi, arguments)
            return replace(self, parameters=whole, failure=None, placed=placed(arguments))
        parameters = list(self.parameters)
        for place, at in pointers(self.abi):
            if isinstance(tensor := arguments[place], LaunchTensor):
                parameters[at] = ctypes.c_uint64(tensor.pointer)
        return replace(self, parameters=tuple(parameters))


class PreparedLaunch(Prepared):
    """A CUDA launch whose tensor pointers are written into slots it owns, so its tuple of C values stays the one the
    kernel packed, and nothing is packed or encoded again."""

    def __init__(self, encoded: Encoded, slots: tuple[tuple[int, ctypes.c_uint64], ...]) -> None:
        super().__init__(encoded.errors)
        self._encoded, self._slots, self._lock = encoded, slots, threading.Lock()

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> PinnedLaunch | None:
        """The launch held to `arguments` on `stream`, in C values of its own that hold their pointers.

        It carries the failure buffers of its launches (`HeldFailures`) when the kernel can fail."""
        encoded = self._encoded
        if encoded.cluster is not None or (grid := encoded.grid) is None or not placed(arguments):
            return None
        values, held = list(encoded.parameters), []
        for place, slot in self._slots:
            if not isinstance(tensor := arguments[place], LaunchTensor):
                return None
            pinned = ctypes.c_uint64(tensor.pointer)
            values[_at(values, slot)] = pinned
            held.append((place, pinned))
        core = core_stack().stream(_handle(stream))
        failures = None
        if encoded.errors is not None and encoded.failure is not None:
            values[_at(values, encoded.failure)] = address = ctypes.c_uint64(0)
            failures = HeldFailures(core, encoded.errors, current_settings().errors.capacity, address)
        stream.note_traps(encoded.name, encoded.traps)
        launch = encoded.native.pinned(core, (grid, encoded.threads, encoded.shared), values)
        return PinnedLaunch(launch, stream, core, encoded, self, tuple(held), failures)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        with self._lock:
            for place, slot in self._slots:
                if not isinstance(tensor := arguments[place], LaunchTensor):
                    raise TypeError(f"{self._encoded.name}: argument {place} is not a device tensor, as when prepared")
                if (address := tensor.pointer) % ALIGNMENT:
                    return self._encoded.rebound(arguments).start(stream, arguments)
                slot.value = address
            self._encoded.start(stream, arguments)


class PinnedLaunch(Pinned):
    """A prepared launch held to one call's tensors on one stream (`PreparedLaunch.pin`), queued by one driver call,
    whose C values hold each tensor's address in a slot of its own (`slots`, by the tensor's place among the
    arguments), which `hold` rewrites."""

    __slots__ = ("_core", "_failures", "_launch", "_name", "_origin", "_prepared", "_slots", "_stream", "_written")

    @property
    def addressed(self) -> bool:
        """True: a launch reads each tensor's buffer address alone, at its slot.

        Its view is the one of the launch it was pinned from. A launch profiler's session queues it through the
        prepared start, which reads each view, and a held call passes the views then."""
        return True

    @property
    def bare(self) -> Callable[[], None]:
        return self._launch

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        """Queue the launch.

        A failing kernel's under a capture or a profiling session takes the prepared start, which refuses the capture
        or spans the launch."""
        if launches.session is not None or (self._failures is not None and self._core.capturing):
            self._prepared.start(self._stream, arguments)
            return
        if self._failures is None:
            self._launch()
        else:
            pending = self._failures.arm(current_origin() or self._origin)
            self._launch()
            self._stream.expect(pending)
        if len(self._written) == 1:
            self._stream.keep_writer(self._name, arguments, self._written[0])
            return
        if self._written:
            self._stream.produced(map(arguments.__getitem__, self._written))
        self._stream.keep_launch(self._name, arguments)

    def __init__(
        self,
        launch: Callable[[], None],
        stream: Stream,
        core: CoreStream,
        encoded: Encoded,
        prepared: Prepared,
        slots: tuple[tuple[int, ctypes.c_uint64], ...],
        failures: HeldFailures | None,
    ) -> None:
        self._launch, self._stream, self._core, self._prepared, self._slots = launch, stream, core, prepared, slots
        self._name, self._written, self._failures, self._origin = (
            encoded.name,
            encoded.written,
            failures,
            encoded.origin,
        )

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Write the address of each argument at a slot into that slot.

        The arguments there are tensors of the views it was pinned for (`takes`), so each pointer is read without a
        check of its type (`_address`)."""
        for place, slot in self._slots:
            slot.value = _address(arguments[place])

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Always: a view records its address modulo 16 (`ViewDescriptor.base_mod_16`), the alignment a launch needs, so
        a tensor of a pinned one's view starts where that one did."""
        return True


@lru_cache(maxsize=SPECIALIZATIONS)
def _holds_tensor(abi: tuple[tuple[str, ParamType], ...]) -> bool:
    """Whether a struct parameter holds a tensor among its fields."""
    return any(
        isinstance(kind, StructType) and any(slot.role == "ptr" for slot in slots(name, kind)) for name, kind in abi
    )


class NVBackend(Compiling[Program]):
    """Compiles each lowered kernel to NVVM IR, then through libNVVM and cuda.core to a cubin, once per key and
    independent of the device, and launches it on the stream of whichever device the stream belongs to."""

    dynamic_shared = True
    family = NV
    has_debugger = True
    makes = Backend.makes | {debug.Artifact.PTX, debug.Artifact.CUBIN, debug.Artifact.SASS}
    name = "nv"
    route = ("nvvm", "the NVVM IR text is compiled by libNVVM through cuda.core")

    def unavailable_reason(self) -> str | None:
        if missing := missing_distributions():
            return (
                f"{', '.join(missing)} not installed, so no NVIDIA device is reachable: install the nvidia extra, "
                "krn[nvidia], which ships for Linux only"
            )
        if core_stack().devices() == 0:
            return "no NVIDIA device is visible to this process"
        return None

    def _options(self, kernel: IrKernel, target: Target) -> tuple[str, ...]:
        _refuse_std_and_march(target)
        stops = bool(breakpoint_sites(kernel))
        return (
            *numeric_flags(target.arch, kernel.contract),
            *((LINEINFO, DEBUG_INFO, NO_OPTIMIZATION) if stops else (LINEINFO,)),
            *optimization_flags(target, debug=stops),
        )

    def may_admit(self, target: Target) -> bool:
        return isinstance(target, NV) and target.sm >= MIN_SM

    def _built(self, lowered: Lowered) -> Program:
        """The program of a lowered kernel, compiled to a cubin."""
        build = self._build(lowered)
        return Program(
            key=lowered.key,
            cubin=build.cubin,
            kernel=lowered.kernel,
            traps=breakpoint_sites(lowered.kernel),
            dynamic_shared=lowered.dynamic_shared,
            held=0 if build.starved is None else build.starved.held,
        )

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
        refuse_without_debugger(program.traps, lowered.target.arch)
        stream.admit(lowered.kernel.name, tuple(arguments))
        if (encoded := self._encoded(program, lowered, arguments, geometry, stream)) is not None:
            return encoded.submit(stream, tuple(arguments))
        device = _context_device(stream)
        planned = plan(kernel, geometry, lowered.target)
        native = device.load(program, planned.threads)
        x, y, z = planned.grid
        threads = planned.threads
        if kernel.cooperative:
            x, y, z, threads = self._resident(native, kernel, (x, y, z, threads), shared, geometry, stream)
        if 0 not in (x, y, z):
            with marked(
                lowered.kernel.name,
                lowered.target.arch,
                id(stream),
                lambda: _handle(stream),
                facts=lambda: _function_facts(native, stream.device, threads, shared),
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
        stream.produced(arguments[index] for index in kernel.writes)
        stream.keep_launch(lowered.kernel.name, tuple(arguments))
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

        A grid of more blocks than the device holds at once of a starved link takes the kernel's crowded one."""
        kernel, shared = program.kernel, program.dynamic_shared
        if kernel.cooperative:
            return None
        device = _context_device(stream)
        planned = plan(kernel, geometry, lowered.target)
        x, y, z = planned.grid
        if 0 < program.held * device.multiprocessors < x * y * z:
            program = self._crowded(lowered, program)
        native = device.load(program, planned.threads)
        return Encoded(
            name=kernel.name,
            arch=lowered.target.arch,
            native=native,
            grid=None if 0 in (x, y, z) else (x, y, z),
            threads=planned.threads,
            cluster=_cluster_shape(geometry),
            shared=shared,
            parameters=c_arguments(kernel.abi, arguments),
            traps=program.traps,
            written=kernel.writes,
            abi=kernel.abi,
            errors=kernel.errors,
            origin=current_origin(),
            placed=placed(arguments),
        )

    def _crowded(self, lowered: Lowered, program: Program) -> Program:
        """`program` on its crowded link, made on the first launch that asks, or `program` itself.

        The crowded link is the compiler's relink for a launch whose blocks wait (`CoreCompiler.crowded`), and the
        program stays as it is where no relink pays."""
        key = f"{lowered.key}:{CROWDED}"
        with self._programs_lock:
            if (crowded := self._programs.get(key)) is None:
                build = self._build(lowered, crowded=True)
                relinked = replace(program, key=key, cubin=build.cubin, held=0)
                crowded = self._programs[key] = program if build.starved is not None else relinked
            return crowded

    def _resident(
        self,
        native: CoreKernel,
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
        native: CoreKernel,
        kernel: IrKernel,
        grid: tuple[int, int, int],
        threads: int,
        cluster: tuple[int, int, int] | None,
        shared_bytes: int,
        arguments: Sequence[HostArgument],
        stream: Stream,
        target: str,
    ) -> None:
        """One kernel launch on `stream`, in the clusters of `cluster` when one is given."""
        core = core_stack().stream(_handle(stream))
        if kernel.errors is not None and core.capturing:
            raise TargetError(
                f"graph capture of {kernel.name}",
                target,
                CAPTURED_ERRORS,
                CAPTURED_ERRORS_INSTEAD,
            )
        parameters: list[Argument] = list(c_arguments(kernel.abi, arguments))
        failures = None
        if kernel.errors is not None:
            failures = FailureBuffer(core, kernel.errors, current_settings().errors.capacity)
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
            core.free(workspace)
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
            stream.expect(pending)

    def launcher[**P, R](
        self,
        device: Device,
        kernel: Kernel[P, R],
        launch: Launch | None = None,
        type_arguments: Mapping[str, Dtype] | None = None,
    ) -> Launcher[P]:
        if missing := missing_distributions():
            raise TargetError(
                "the nv backend",
                f"{device.target.arch} ({device.adapter.name})",
                f"{', '.join(missing)} not installed",
                "install the nvidia extra, krn[nvidia] (mb dep install --env krn). CUDA runs only through the NVVM "
                "route, which has no fallback here, so this launch is refused",
            )
        return super().launcher(device, kernel, launch, type_arguments)

    def _build(self, lowered: Lowered, *, sass: Path | None = None, crowded: bool = False) -> Build:
        """The build of the lowered text, held in process memory by its stack and key.

        A launch on any device and an inspection of one kernel so share one compile, with or without a cache directory.
        `crowded` asks for that build linked for a launch whose blocks wait (`CoreCompiler.crowded`), kept beside it
        under a key of its own."""
        flags = (*lowered.options, f"threads={lowered.threads}", f"shared={lowered.dynamic_shared}")
        identity = ArtifactIdentity(
            route=route(lowered.target.arch),
            flags=(*flags, CROWDED) if crowded else flags,
            semantic="",
            source_digest=ArtifactIdentity.digest_of(lowered.text),
        )
        directory = current_settings().cache.kept
        cubins = None if directory is None else Cubins(directory / "cuda-python", current_settings().cache.disk_bytes)
        key = f"{lowered.key}:{CROWDED}" if crowded else lowered.key
        build = _BUILDS.get(key)
        if build is None:
            build = self._stored(lowered, identity, cubins, crowded=crowded)
        if sass is not None and (build.sass is None or build.sass.tool != tool_version(sass)):
            build = replace(build, sass=listing(build.cubin, sass, lowered.target.arch))
            if cubins is not None:
                cubins.save(identity, build)
        _remember(key, build)
        return build

    def _compiled(self, lowered: Lowered, *, crowded: bool) -> Build:
        """What the compiler builds of the lowered text, or for `crowded` what it relinks that build to."""
        compiler = core_stack().compiler(lowered.target.arch)
        if crowded:
            return compiler.crowded(lowered.text, self._build(lowered), lineinfo=True)
        return compiler.build(
            lowered.text,
            lowered.options,
            lineinfo=True,
            debug=DEBUG_INFO in lowered.options,
            shared=lowered.dynamic_shared,
        )

    def _stored(self, lowered: Lowered, identity: ArtifactIdentity, cubins: Cubins | None, *, crowded: bool) -> Build:
        """The build the disk cache holds under `identity`, else a new compile saved there."""
        build = None if cubins is None else cubins.load(identity)
        if build is None:
            build = self._compiled(lowered, crowded=crowded)
            if cubins is not None:
                cubins.save(identity, build)
        return build


NVVM_LEVELS = {Opt.O0: 0, Opt.O1: 1, Opt.O2: 2, Opt.O3: 3}


def optimization_flags(target: Target, *, debug: bool) -> tuple[str, ...]:
    """The libNVVM level `compile.cuda.opt` names, as `-opt=<n>`, and none when it is unset. libNVVM takes 0 to 3 only,
    so size and fast-compile are refused by name."""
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
    return libnvvm_flags(arch, fma=contract.contraction is not Contraction.NONE)


CAPTURED_ERRORS = "its error buffer is read back after the launch, and a graph has no marker to settle that read"
CAPTURED_ERRORS_INSTEAD = "launch the kernel outside the graph, which settles its errors at the next sync"
GRID_WORKSPACE_BYTES = 8


def _cooperative_grid(
    name: str, device: str, geometry: tuple[int, int, int, int], capacity: int, capped: bool
) -> tuple[tuple[int, int, int, int], str | None]:
    """The grid a cooperative launch may use and the note of any cap, or a refusal that says what the device lacks."""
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


def core_stack() -> type[CUDACoreStack]:
    """The `cuda.core` stack, which the runtime and this backend share.

    Imported here, not at module top, because `cuda.core` is installed on Linux only."""
    from .core.cuda_stack import CUDACoreStack

    return CUDACoreStack


def _remember(key: str, build: Build) -> None:
    """Hold `build` as the newest entry under `key`, dropping the oldest entries past `SPECIALIZATIONS`."""
    _BUILDS.pop(key, None)
    _BUILDS[key] = build
    while len(_BUILDS) > SPECIALIZATIONS:
        del _BUILDS[next(iter(_BUILDS))]


def _handle(stream: Stream) -> int:
    if not _speaks_cuda(stream):
        raise TypeError(f"the nv backend launches on a CUDA stream, not {type(stream).__name__}")
    return stream.__cuda_stream__()[1]


def _speaks_cuda(stream: Stream) -> TypeGuard[CudaStream]:
    """Whether a stream speaks the CUDA stream protocol."""
    kind = type(stream)
    if (speaks := _CUDA_TYPES.get(kind)) is None:
        speaks = _CUDA_TYPES[kind] = issubclass(kind, CudaStream)
    return speaks


@lru_cache(maxsize=SPECIALIZATIONS)
def _function_facts(native: CoreKernel, device: Device, block: int, shared: int) -> FunctionFacts:
    """The launched function's local bytes, theoretical occupancy and resident blocks on `device`.

    They depend only on the function, the card and the geometry (`block`, `shared`), so launches share one reading."""
    if (ordinal := device.ordinal) is None:
        raise TypeError(f"{device.adapter.name} has no CUDA ordinal, so its kernel has no occupancy")
    return FunctionFacts(
        local_bytes=native.local_bytes(ordinal),
        occupancy_pct=native.occupancy(ordinal, block, shared),
        resident_blocks=native.resident_blocks(block, shared),
    )


def _context_device(stream: Stream) -> ContextDevice:
    """The device a stream belongs to, as the context that holds the programs a cuda-python launch runs."""
    if not isinstance(stream.device, ContextDevice):
        raise TypeError(f"the nv backend launches on a CUDA device, not {type(stream.device).__name__}")
    return stream.device


def _at(values: Sequence[Argument], slot: ctypes.c_uint64) -> int:
    """The place of `slot`, the very C value a prepared launch owns, among its values."""
    return next(at for at, value in enumerate(values) if value is slot)


backend = NVBackend()
