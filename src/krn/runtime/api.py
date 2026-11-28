"""The host side: devices, streams, events, launches and graphs. Python that stays out of the way of the device.

The rules this module is built around:

* Every enqueue is non-blocking and returns at once. Completion is an `Event`, and an `Event` is awaitable, so a device
  is one more thing an `asyncio` program waits for. A waiter thread resolves the future with
  `loop.call_soon_threadsafe`: it blocks in a blocking-sync event on CUDA or HIP, in a shared-event listener on Metal,
  and a finished task is the signal on the CPU pool. No host function is used on the completion path, because a host
  function is never called once the CUDA context has an error, and an `await` built on it would hang forever. On the
  free-threaded build the waiter runs Python in parallel with the event loop.
* The current stream is a `ContextVar`. Each asyncio task and each thread has its own, so concurrent tasks use
  separate streams without passing one around, and `async with device.stream():` scopes it to the task.
* The device scope is a `ContextVar` the same way: `with device:` makes it the device of the task, and `device()`
  reads it.
* A launch has a slow path (the first call: capture, compile, cache) and a fast path (every call after). The fast path
  is a prebound `Launcher` or `Bound`: arguments marshalled into one preallocated struct, one driver call, no kwargs
  parsing, no allocation. A graph removes even that driver call per kernel.

This module is the contract. A vendor implements `Device`, `Stream`, `Event`, `Launcher`, `Bound` and `Graph`, and its
device class is the `DEVICE` of the module `VENDOR_MODULES` names for its vendor; everything above (kernels, families,
examples) is written against these classes only. The backend a launch runs on is a `krn.backends.Backend` instance.
`Device.current()` finds the system with `detect()` and picks the backend of its vendor.

The binding ABI for other languages (Rust, JavaScript) is narrow: it needs `capture` to the emitted `Unit.source`
and the launch descriptor of `Launcher`, and nothing from `krn.frontend`.
"""

import asyncio
import hashlib
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from fractions import Fraction
from functools import cached_property, partial
from importlib import import_module
from types import TracebackType
from typing import TYPE_CHECKING, ClassVar, NoReturn, Self, cast, overload
from typing import Literal as L

import numpy as np

from .._devices.allocation import Route
from .._devices.facts import Telemetry
from .._devices.placement import Placement, Selection, select, startup_default
from .._devices.session import DeviceSession
from ..backends import Backend
from ..compiler.dtypes import Dtype as ElementDtype
from ..compiler.dtypes import from_sketch
from ..debug import Described
from ..errors import BackendUnavailable, DeviceError, ProbeError, Span, StaleDeviceError, TargetError
from ..facts.targets import Dtype, Feature, Target
from ..frontend.geometry import Blocks, Items, Tiles
from ..frontend.memory import SupportsDLPack, Tensor, Vector
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..hw.enums import DeviceKind, Vendor
from ..hw.system import System
from ..types.numbers.floating import FloatingPoint, Selector
from ..types.numbers.scalar import Scalar
from .settings import Settings, current_settings, retained

COUNT_MAX = 2**31 - 1  # the most blocks along a grid axis, so a block index fits a signed 32-bit integer

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..exceptions import PendingLaunch
    from ..frontend.kernel import Kernel
    from ..frontend.pipeline import Lane
    from .launcher import Launcher

type Launch = Items | Blocks | Tiles
type HostArgument = Tensor | np.ndarray | np.generic | Scalar | int | float | complex | Fraction | DataclassInstance
type Returned = Tensor | tuple[Tensor, ...] | None  # the array a kernel returns, the arrays of several, or none

log = logging.getLogger(__name__)


class Event(ABC):
    """A point in a stream's order. Awaiting it suspends the awaiting task only; `done()` never blocks.

    `subscribe` is the loop-neutral hook that awaiting is built on: its callback runs once, on the thread that resolves
    the event. A loop that is not asyncio bridges it with its own thread-safe re-entry, such as Trio's
    `TrioToken.run_sync_soon`.
    """

    @abstractmethod
    def done(self) -> bool: ...

    @abstractmethod
    def subscribe(self, callback: Callable[[], None]) -> bool:
        """Run once on the resolving thread; return True if already resolved without retaining the callback."""

    @property
    @abstractmethod
    def error(self) -> BaseException | None:
        """What the device reported for the work before this event, once it is done; None when that work succeeded."""

    @abstractmethod
    def wait(self, timeout: float | None = None) -> None:
        """Block the host until completion; concrete device events implement this."""

    def __await__(self) -> Generator[asyncio.Future[None]]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if self.subscribe(partial(self._wake, loop, future)):
            self._deliver(future)
        return future.__await__()

    def _wake(self, loop: asyncio.AbstractEventLoop, future: asyncio.Future[None]) -> None:
        try:
            loop.call_soon_threadsafe(self._deliver, future)
        except RuntimeError:  # the loop closed while its task waited, and nobody is left to resume
            log.debug("event completed after its event loop closed")

    def _deliver(self, future: asyncio.Future[None]) -> None:
        error = self.error
        if future.done():  # the awaiting task was cancelled, so no task is left to raise a failure of the event
            if error is not None:
                log.error("an awaited event failed after its waiter was cancelled", exc_info=error)
        elif error is None:
            future.set_result(None)
        else:
            future.set_exception(error)

    @abstractmethod
    def elapsed_since(self, earlier: Event) -> float:
        """Milliseconds between two events of one device, measured by the device clock."""


class Stream(Described, ABC):
    """An in-order queue of device work: a CUDA or HIP stream, a Metal command queue, a serial lane of the CPU pool."""

    @property
    @abstractmethod
    def device(self) -> Device:
        """The device whose work this stream queues; a backend's stream returns its own device type."""

    @property
    def capturing(self) -> bool:
        """Is a graph being captured on this stream? Libraries must not plan, allocate or sync while it is."""
        return False

    @abstractmethod
    def keep_launch(self, name: str, arguments: tuple[HostArgument, ...]) -> None:
        """Hold a launch's arguments until a marker after it has completed; the device reads them until then."""

    @abstractmethod
    def release(self) -> None:
        """Release the holds of the launches this stream has finished. A sync or a drain calls it once the device has
        passed its marker, so the arguments of a finished launch are no longer held."""

    def admit(self, name: str, arguments: tuple[HostArgument, ...]) -> None:
        """Refuse a launch before it is enqueued, when its stream can no longer run work. A stream that cannot fault
        admits every launch."""

    def note_traps(self, name: str, sites: tuple[Span, ...]) -> None:
        """Record the breakpoint sites of a launched kernel, which a device fault of its launches explains. A stream
        that cannot fault keeps none."""

    @abstractmethod
    def pending_launches(self) -> tuple[str, ...]:
        """The names of the launches queued on this stream that have not completed, oldest first."""

    @abstractmethod
    def expect(self, launch: PendingLaunch) -> None:
        """Hold this launch's error buffer until a marker recorded after it settles it, once the device has passed the
        marker: a sync, an event wait or a host read of a tensor the launch wrote does so and raises the failure.
        The stream holds each expected launch until then, so a failure survives a dropped event; launches settle in
        launch order."""

    @abstractmethod
    def produced(self, arguments: Iterable[HostArgument]) -> None:
        """Make this stream the producer of every tensor the arguments pass, since a launch on it may have written them.
        A read of such a tensor on another stream then waits for this one."""

    @abstractmethod
    def record(self) -> Event: ...

    @abstractmethod
    def wait(self, event: Event) -> None:
        """Make later work on this stream wait for an event of another stream, without blocking the host."""

    def keep(self, *held: Tensor | np.ndarray) -> None:
        """Hold these objects until the work enqueued before this call completes. A library calls it right after it
        enqueues, with its operands and its workspace, so they outlive the device's reads of them."""
        self.keep_launch("library", held)

    def __enter__(self) -> Self:
        """Make this the current stream of the running thread or task. Leaving restores the previous one."""
        _tokens.set((*_tokens.get(), current_stream.set(self)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        *outer, token = _tokens.get()
        current_stream.reset(token)
        _tokens.set(tuple(outer))

    async def __aenter__(self) -> Self:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)
        await self.record()


current_stream: ContextVar[Stream | None] = ContextVar("krn_current_stream", default=None)
_tokens: ContextVar[tuple[Token[Stream | None], ...]] = ContextVar("krn_stream_tokens", default=())


class Graph[**P](ABC):
    """Recorded launches that replay with one call per graph, typed by the function they were recorded from.

    CUDA uses stream capture, Metal an indirect command buffer built from the dispatches a capture queued, and CPU
    replays a dependency DAG on its worker pool. CUDA and Metal require the recorded arguments; rebinding raises
    TargetError. run.graphs=False explicitly selects plain launches on every runtime backend.
    """

    @abstractmethod
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        """Replay with new arguments. The checker verifies them against the recorded function.

        CPU graphs swap tensors and structs by identity. CUDA and Metal require the recorded arguments; record a new
        graph for new arguments. Mutable tensor contents may change between replays on every backend.
        """

    @abstractmethod
    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Event: ...


class Device(ABC):
    """One GPU of one discovery generation: its hardware facts (`adapter`), its alias in that session, and the runtime
    state its launches use. A GPU that no backend launches on is an `UnlaunchedDevice`; an NVIDIA GPU is a `CUDADevice`.
    `default_backend` is named only by a device a backend launches on."""

    default_backend: ClassVar[Backend]  # the backend a launch uses unless one is configured
    _settings_override: Settings | None = None

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        self.adapter, self.alias, self.generation = adapter, alias, generation
        self._launchers: dict[Hashable, Launcher[...]] = {}
        self._launchers_lock = threading.Lock()  # built here: a cached property has no lock of its own

    def __repr__(self) -> str:
        return f"Device(alias={self.alias}, {self.token}, {self.adapter.architecture})"

    @property
    def token(self) -> str:
        return self.adapter.token

    @property
    def label(self) -> str:
        """The tag a report line starts with, named by the target: `[device apple_m4]`, `[device neon]` on the CPU."""
        return f"[device {self.target.arch}]"

    @property
    def kind(self) -> DeviceKind:
        return self.adapter.kind

    @property
    def ordinal(self) -> int | None:
        return self.adapter.ordinal

    @property
    def target(self) -> Target:
        """The compile target of the adapter; ProbeError when its architecture and PCI product match no row krn has."""
        if (target := self.adapter.target) is None:
            raise ProbeError(
                f"{self.adapter.name} has no compile target: its architecture and PCI product match no row krn has",
                "Use a device of krn.devices(), which names its target",
            )
        return target

    @property
    def refusal(self) -> str | None:
        """Why no backend launches on this device, naming what is missing and the remedy; None when one does."""
        return None

    @property
    def launches(self) -> bool:
        return self.refusal is None

    def reads(self, owner: Device) -> bool:
        """Whether a launch on this device may read the memory `owner` owns: only its own, until a peer route is
        measured and verified."""
        return owner is self

    def require_current(self) -> None:
        """Refuse to launch, allocate or stream on a device whose discovery generation rediscovery has replaced."""
        if (current := current_generation()) != self.generation:
            raise StaleDeviceError(
                f"generation {self.generation} was replaced by generation {current}",
                "Look the device up again with krn.device(alias)",
            )

    def require_open(self) -> None:
        """Refuse work on a device that was closed. A device with nothing to close is always open."""
        return None

    def on_worker(self) -> bool:
        """Whether the calling thread is a worker of this device's lane pool, which a call that waits on its own lane
        would wait on forever. A device without a pool has no worker thread."""
        return False

    def __enter__(self) -> Self:
        """Make this the device of the running thread or task, which `device()` returns while the scope is open. Leaving
        restores the scope that was current before."""
        self.require_current()
        _device_tokens.set((*_device_tokens.get(), current_device.set(self)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        *outer, token = _device_tokens.get()
        current_device.reset(token)
        _device_tokens.set(tuple(outer))

    @property
    @abstractmethod
    def toolchain(self) -> str:
        """The compiler and language versions that build this device's programs."""

    @property
    def fingerprint(self) -> str:
        """Changes with the compile facts or the toolchain, so a specialization built before it is not reused."""
        return hashlib.sha256(f"{self._facts_digest}\0{self.toolchain}".encode()).hexdigest()

    def require(self, capability: Feature | Dtype, *, instead: str) -> None:
        """Raise TargetError unless the target lists the feature, or the dtype as storage."""
        target = self.target
        listed = target.has(capability) if isinstance(capability, Feature) else capability in target.storage
        if not listed:
            raise TargetError(capability.value, target.arch, f"the {target.arch} table does not list it", instead)

    def require_limit(self, name: str, needed: int, *, instead: str) -> None:
        """Raise TargetError when a probed limit is below `needed`, and ProbeError when the probe reported no value."""
        limits = self.adapter.limits
        probed = {
            "compute_units": limits.compute_units,
            "max_threads_per_block": limits.max_threads_per_block,
            "shared_memory_per_block": limits.shared_memory_per_block,
            "registers_per_block": limits.registers_per_block,
            "max_buffer_length": self.adapter.memory.max_buffer_length,
        }
        if (value := probed[name]) is None:
            raise ProbeError(
                f"cannot tell whether {name} >= {needed} on {self.adapter.name}: the {self.adapter.source} probe "
                "reported none",
                f"Instead: {instead}",
            )
        if value < needed:
            raise TargetError(
                name, self.target.arch, f"{self.adapter.name} has {value}, below the {needed} needed", instead
            )

    def require_block_threads(self, kernel: str, threads: int) -> None:
        """Raise TargetError when a block of `threads` is above the device's probed maximum threads per block. A device
        whose facts state no maximum (the CPU) takes any block, and the refusal names the device's own limit."""
        limit = self.adapter.limits.max_threads_per_block
        if limit is None or threads <= limit:
            return
        raise TargetError(
            f"a block of {threads} threads for `{kernel}`",
            self.target.arch,
            f"{self.adapter.name} runs at most {limit} threads per block",
            f"launch with a block of at most {limit} threads, and cover the rest with more blocks",
        )

    def require_grid(self, kernel: str, grid: tuple[int, int, int]) -> None:
        """Raise TargetError for a grid with more blocks along an axis than the device's maximum.

        No axis takes more than 2**31 - 1 blocks on any device, so a block index fits the signed 32-bit integer it may
        meet in a kernel without a cast. The refusal names the axis and its limit."""
        limits = tuple(min(limit, COUNT_MAX) for limit in self.adapter.limits.max_grid or (COUNT_MAX,) * 3)
        for axis, blocks, limit in zip("xyz", grid, limits, strict=True):
            if blocks > limit:
                raise TargetError(
                    f"a grid of {blocks} blocks along {axis} for `{kernel}`",
                    self.target.arch,
                    f"{self.adapter.name} launches at most {limit} blocks along {axis}",
                    f"put the longer extent on x, which takes {limits[0]}, or cover it with a loop in each block",
                )

    @cached_property
    def _facts_digest(self) -> str:
        """SHA-256 over the facts a compile depends on, in a fixed order: the sorted sets of the target row, then the
        probed limits. The adapter's name and probe stay out of it."""
        target, limits = self.target, self.adapter.limits
        facts = (
            target.arch,
            sorted(feature.value for feature in target.features),
            sorted(dtype.value for dtype in target.storage),
            sorted(dtype.value for dtype in target.mma),
            sorted(target.scaled),
            self._subgroups(),
            limits.max_threads_per_block,
            limits.shared_memory_per_block,
            limits.registers_per_block,
            limits.compute_units,
            self.adapter.memory.max_buffer_length,
        )
        return hashlib.sha256(repr(facts).encode()).hexdigest()

    def _subgroups(self) -> tuple[int, ...]:
        """The subgroup sizes the probe reported, else the target's lockstep width."""
        limits = self.adapter.limits
        if limits.subgroup_sizes is not None:
            return limits.subgroup_sizes
        if limits.subgroup_size is not None:
            return (limits.subgroup_size,)
        return (self.target.warp_size,)

    def readings(
        self, *, interval: float | None = None, during: Callable[[], None] | None = None, every: float | None = None
    ) -> Telemetry:
        """A fresh reading of this device's sensors, never cached.

        It is one snapshot, a sample over `interval` seconds, or a sample over one run of `during`: the readings that
        come from counters (power, energy, the time at each clock) then describe exactly that work, and `interval` is
        the time it took. With `every`, a second thread reads the counters at that period while `during` runs, as
        fast as one reading allows, and `slices` holds the run cut at those readings."""
        if (interval is not None and during is not None) or (every is not None and during is None):
            raise ValueError("readings takes an interval or a call to read during, and `every` only with the call")
        if every is not None and every <= 0:
            raise ValueError("every must be positive")
        if during is not None:
            started = time.perf_counter()
            sensors = self.adapter.during(during, every)
            interval = sensors.window_s or time.perf_counter() - started  # the counters' own window where they have one
        else:
            sensors = self.adapter.snapshot() if interval is None else self.adapter.sample(interval=interval)
        return Telemetry(
            name=self.adapter.name,
            token=self.token,
            taken_at=datetime.now(UTC),
            interval=interval,
            _sensors=sensors,
        )

    @property
    def settings(self) -> Settings:
        """An explicit device snapshot, or the current launch snapshot."""
        return self._settings_override or current_settings()

    @settings.setter
    def settings(self, value: Settings) -> None:
        self._settings_override = value

    @classmethod
    def current(cls) -> Device:
        """The innermost device scope of this thread or task, else the startup default. The first call detects the
        system and builds its backend's device."""
        return scoped if (scoped := current_device.get()) is not None else default_device()

    @property
    @abstractmethod
    def default_stream(self) -> Stream:
        """Where launches go when the thread or task has no current stream."""

    @abstractmethod
    def launch_stream(self) -> Stream:
        """The current stream of this thread or task when this device owns it, else the default stream. Raises for a
        stream of another device, so a launch learns of it before anything is compiled."""

    def dlpack_stream(self) -> int | None:
        """The stream handle a DLPack exchange orders a producer's writes on, or None where no stream orders them."""
        return None

    @abstractmethod
    def stream(self) -> Stream: ...

    @abstractmethod
    def _upload[E: Scalar, R: Rank](
        self, array: np.ndarray, *, packed: bool = False, route: Route = Route.COPY, normalized: bool = False
    ) -> Tensor[E, R]:
        """A device copy of a host array, with the element type of the array and its strides. The copy is
        enqueued on the
        launch stream, not awaited, and the device keeps the host array alive until the copy completes. `packed` copies
        a float4 array's codes two to a byte as f4e2m1x2; a launch sets it for a parameter declared so. `route` and
        `normalized` go into the allocation record."""

    def copy[T: Scalar](self, destination: Vector[T], source: Vector[T], *, after: Event) -> Event:
        """Enqueue a copy on a copy engine once `after` has resolved, and return the event that says it is done."""
        raise NotImplementedError(f"{type(self).__name__} has no copy engine yet")

    def _import_dlpack[E: Scalar](
        self, source: SupportsDLPack, dtype: type[E], *, write: bool = False, copy: bool = False
    ) -> Tensor[E]:
        """A device tensor over the memory of a DLPack producer, with no copy. A backend without a zero-copy route
        refuses by name, and the copy routes stay explicit."""
        raise TargetError(
            "from_dlpack",
            self.target.arch,
            f"{self.token} has no zero-copy import yet",
            "copy the array with krn.tensor(x, device=...)",
        )

    @abstractmethod
    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> Event:
        """Enqueue a copy of the first `nbytes` bytes of `source` into `destination` at `destination_offset`, once
        `after` has resolved, and return the event that says it is done. Both tensors live on this device. A backend
        without a byte copy refuses it with the name of the backend."""

    @abstractmethod
    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        """Enqueue the copy of a device tensor back into the host array `_upload` copied it from, on the launch
        stream after the work queued before it, and return the event that says it is done. A backend that keeps its
        arrays on the host has nothing to copy and refuses it by name."""

    def lane(self) -> Lane:
        """A stream whose tasks are Python callables, for the host stages of a pipeline."""
        raise NotImplementedError(f"{type(self).__name__} has no host lanes yet")

    def _backend(self) -> Backend:
        """The backend a launch or a graph on this device runs on: the configured one, else the device's default."""
        return (self._settings_override or current_settings()).backend or self.default_backend

    def launcher[**P, R, S, **Q](
        self,
        kernel: Kernel[P, R, S, Q],
        launch: Launch | None = None,
        configuration: DataclassInstance | None = None,
        type_arguments: Mapping[str, ElementDtype] | None = None,
    ) -> Launcher[P]:
        """Compile on first use and cache by specialization, on the backend that runs this device's launches. With no
        launch, infer geometry on every call. One launcher serves each kernel, launch, configuration, type arguments and
        settings, so its plans outlive the call that made them."""
        backend = self._backend()
        # A configuration is a frozen struct, hashable by value; the checker sees the `DataclassInstance` it is typed as
        # as possibly unhashable. The type arguments are a frozen view of the mapping, so the key is hashable too.
        types = tuple(sorted((type_arguments or {}).items(), key=lambda item: item[0]))
        key = (backend, kernel, launch, cast("Hashable", configuration), types, self.settings.key)
        with self._launchers_lock:
            if key not in self._launchers:
                self._launchers[key] = backend.launcher(self, kernel, launch, configuration, type_arguments)
            return self._launchers[key]

    @overload
    def _empty[T: Scalar](self, dtype: type[T], length: int, /) -> Tensor[T, L[1]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], rows: int, columns: int, /) -> Tensor[T, L[2]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], *shape: int) -> Tensor[T]: ...
    @overload
    def _empty(self, dtype: Selector, *shape: int) -> Tensor[FloatingPoint]: ...
    @abstractmethod
    def _empty[T: Scalar](self, dtype: type[T] | Selector, *shape: int) -> Tensor[T] | Tensor[FloatingPoint]:
        """Uninitialized memory of `shape`, dense. One length gives a vector, two a matrix; a selector such as
        `T.fp.mmax(16)` resolves for the target."""

    @overload
    def _full[T: Scalar](self, dtype: type[T], shape: int, value: bool | int | float) -> Tensor[T, L[1]]: ...
    @overload
    def _full[T: Scalar](
        self, dtype: type[T] | Selector, shape: int | tuple[int, ...], value: bool | int | float
    ) -> Tensor[T]: ...
    def _full(self, dtype: type[Scalar] | Selector, shape: int | tuple[int, ...], value: bool | int | float) -> Tensor:
        """A tensor of `shape` filled with `value`, built on the host and copied once.

        It adopts the element type by the kernel-literal rule: the value must fit, else OverflowError, and a bool fills
        a bool tensor only."""
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        element = from_sketch(resolved).literal(value, "krn.full: the value")
        return self._upload(np.full(shape, element, dtype=self._numpy_dtype(resolved)), route=Route.FACTORY)

    @abstractmethod
    def _numpy_dtype[T: Scalar](self, dtype: type[T]) -> np.dtype:
        """The numpy dtype this device's arrays hold a krn element type as: the one `empty` allocates in."""

    def graph[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """Record every launch `fn(*args, **kwargs)` makes, once, on the backend that runs this device's launches.
        Replaying the graph needs no Python per launch; a backend that records none refuses by name."""
        return self._backend().graph(self, fn, *args, **kwargs)

    @abstractmethod
    def record(self) -> Event:
        """An awaitable event for everything queued so far on every stream of the device, not only the calling task's.
        `await device.record()` suspends the task until that work has run, and raises its failures."""

    def sync(self) -> None:
        """Block until everything queued so far on every stream of the device has run, then raise its failures."""
        self.record().wait()


current_device: ContextVar[Device | None] = ContextVar("krn_current_device", default=None)
_device_tokens: ContextVar[tuple[Token[Device | None], ...]] = ContextVar("krn_device_tokens", default=())


# each vendor's device module, imported on first use: its `DEVICE` is the vendor's device class
VENDOR_MODULES = {Vendor.NV: "krn.runtime.cuda_backend", Vendor.APPLE: "krn.runtime.metal_backend"}
HOST_MODULE = "krn.runtime.cpu_backend"  # the host CPU's device module, whose `DEVICE` is the class `_build_host` makes
_SESSION_LOCK = threading.Lock()
_SESSION: DeviceSession | None = None
_GENERATION = 0  # the newest discovery generation; each rediscovery starts the next


class UnlaunchedDevice(Device):
    """A GPU that no backend launches on here. Its hardware facts stay readable through `adapter`, and every runtime
    method refuses with the reason."""

    def __init__(self, adapter: Adapter, alias: int, generation: int, *, reason: str) -> None:
        super().__init__(adapter, alias, generation)
        self._reason = reason

    @property
    def refusal(self) -> str:
        return self._reason

    def _refuse(self) -> NoReturn:
        raise BackendUnavailable(self._reason)

    @property
    def toolchain(self) -> str:
        self._refuse()

    @property
    def default_stream(self) -> Stream:
        self._refuse()

    def launch_stream(self) -> Stream:
        self._refuse()

    def stream(self) -> Stream:
        self._refuse()

    def _upload[E: Scalar, R: Rank](
        self, array: np.ndarray, *, packed: bool = False, route: Route = Route.COPY, normalized: bool = False
    ) -> Tensor[E, R]:
        self._refuse()

    def record(self) -> Event:
        self._refuse()

    def _empty(self, dtype: type[Scalar] | Selector, *shape: int) -> NoReturn:
        self._refuse()

    def _numpy_dtype[T: Scalar](self, dtype: type[T]) -> np.dtype:
        self._refuse()

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> Event:
        self._refuse()

    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        self._refuse()


def device_session() -> DeviceSession:
    """The devices of the current discovery generation, detected on first use and shared by every thread."""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = _discover()
        return _SESSION


def rediscover() -> DeviceSession:
    """Detect the machine again. The new session replaces the old, so a device of an older generation is stale."""
    global _SESSION
    with _SESSION_LOCK:
        System.detect.cache_clear()
        _SESSION = _discover()
        return _SESSION


def current_generation() -> int:
    """The newest discovery generation. Launches read it without the lock: a stale read only lags a rediscovery."""
    return _GENERATION


def _discover() -> DeviceSession:
    global _GENERATION
    _GENERATION += 1
    return DeviceSession.discover(System.detect(), generation=_GENERATION, build=_build_device, host=_build_host)


def _build_host(adapter: Adapter, alias: int, generation: int) -> Device:
    """The host CPU as a device. Its runtime is always importable; it launches only where llvmlite is installed, and its
    `refusal` says so."""
    return import_module(HOST_MODULE).DEVICE(adapter, alias, generation)


def _build_device(adapter: Adapter, alias: int, generation: int) -> Device:
    """The device of a GPU: the class its vendor's module names when that module loads here, else an unlaunched device
    that says why. Only the vendor's module is imported, so a program that never touches a card loads no runtime."""
    named = f"{adapter.name} ({adapter.token}) needs the {adapter.vendor.name.lower()!r} runtime"
    if (module := VENDOR_MODULES.get(adapter.vendor)) is None:
        return UnlaunchedDevice(
            adapter,
            alias,
            generation,
            reason=f"{named}, which krn does not launch yet: its Python-native backend is not built (hip-python or "
            "FlyDSL for AMD, llvmlite SPIR-V for Intel). Its hardware facts stay readable through "
            "krn.hw. Instead, launch on a device of `krn.devices()`.",
        )
    try:
        device_class: type[Device] = import_module(module).DEVICE
    except (ImportError, AttributeError) as error:
        return UnlaunchedDevice(
            adapter,
            alias,
            generation,
            reason=f"{named} in {module}, which cannot load: {error}. If the extra is missing, install "
            f"krn[{adapter.vendor.name.lower()}]. Instead, launch on a device of `krn.devices()`.",
        )
    return device_class(adapter, alias, generation)


def _launchable(device: Device) -> Device:
    """The device itself when a backend launches on it, else the BackendUnavailable that says why."""
    if (reason := device.refusal) is not None:
        raise BackendUnavailable(reason)
    return device


def device(selector: int | str | None = None) -> Device:
    """Without a selector, the default device kernels launch on: the usable GPU of the lowest runtime ordinal. A machine
    with none raises a DeviceLookupError that says why. With an index, the device at that index of `devices()`; with a
    device token, the device it names in the current discovery generation. Neither changes a scope."""
    if selector is None:
        return Device.current()
    return _launchable(device_session().device(selector))


def devices() -> Iterator[Device]:
    """Each device krn can launch on here, in index order: every GPU whose backend loads. An adapter no backend launches
    is not listed."""
    yield from device_session().usable


def require_byte_range(destination_nbytes: int, source_nbytes: int, nbytes: int, destination_offset: int) -> None:
    """Refuse a byte copy that would read past its source or write past its destination, before anything is queued."""
    if not 0 <= nbytes <= source_nbytes or not 0 <= destination_offset <= destination_nbytes - nbytes:
        raise ValueError(
            f"copying {nbytes} bytes at destination offset {destination_offset} needs a source of at least {nbytes} "
            f"bytes and a destination of at least {destination_offset + nbytes} bytes, got {source_nbytes} and "
            f"{destination_nbytes}"
        )


def argument_owners(arguments: Iterable[HostArgument]) -> Iterator[Device]:
    """The device that owns each tensor the arguments pass, struct fields included. A NumPy array places nothing: it is
    copied to the device the launch runs on."""
    for argument in arguments:
        if isinstance(argument, Tensor):
            yield argument.device
        elif is_dataclass(argument) and not isinstance(argument, type):
            yield from argument_owners(getattr(argument, member.name) for member in fields(argument))
        elif isinstance(argument, partial):
            yield from argument_owners((*argument.args, *argument.keywords.values()))


def holds_host_array(argument: HostArgument) -> bool:
    """Whether a launch reads this argument from host memory: a NumPy array, a struct with one among its fields, or a
    partial that binds one."""
    if isinstance(argument, np.ndarray):
        return True
    if isinstance(argument, partial):
        return any(holds_host_array(bound) for bound in (*argument.args, *argument.keywords.values()))
    return (
        is_dataclass(argument)
        and not isinstance(argument, type)
        and any(holds_host_array(getattr(argument, field.name)) for field in fields(argument))
    )


def place(arguments: Iterable[HostArgument], explicit: Device | None = None) -> Device:
    """The device a host launch runs on, chosen by `select`: the device a bracket names, else the scope it is entered
    in, else the one device its arguments live on, else the startup default. The chosen device is opened, and no
    argument is copied to it."""
    return _choose(arguments, explicit).device


def explain_placement(arguments: Sequence[HostArgument], explicit: Device | None = None) -> Placement:
    """`place` as a report: the same choice, the stream it would enqueue on and the backend it names. A refusal is
    returned, not raised. The chosen device's stream is checked, as a launch checks it; nothing is allocated or
    submitted."""
    session, run = device_session(), current_settings().run
    owners = tuple(dict.fromkeys(owner.token for owner in argument_owners(arguments)))
    default = ""
    try:
        default = startup_default(session, run.target, run.device).token
        chosen = _choose(arguments, explicit)
        chosen.device.launch_stream()
    except DeviceError as error:
        return Placement(owners=owners, default=default, refusal=str(error))
    kind = "current" if current_stream.get() is not None else "default"
    return Placement(
        owners=owners,
        default=default,
        winner=chosen.device.token,
        source=chosen.source,
        stream=f"{kind} stream of {chosen.device.token}",
        backend=chosen.device._backend().name,
    )


def _choose(arguments: Iterable[HostArgument], explicit: Device | None) -> Selection:
    session = device_session()
    scope = current_device.get()
    if scope is not None:
        scope.require_current()
    if explicit is not None:
        explicit.require_current()
    arguments = tuple(arguments)
    residents = tuple(argument_owners(arguments))
    for owner in residents:
        if owner.generation != session.generation:
            raise StaleDeviceError(
                f"argument memory of {owner.token} is from generation {owner.generation}, "
                f"but generation {session.generation} is current",
                "Make the arrays again: a rediscovery replaces every device of an older generation",
            )
    run = current_settings().run
    default = startup_default(session, run.target, run.device)
    chosen = select(launch=explicit, scope=scope, residents=residents, default=default)
    _launchable(chosen.device)
    return chosen


@retained
def default_device() -> Device:
    """The device the run device pins, else the one the run target names, else the session's default; one device per
    discovery generation, shared by every thread."""
    run = current_settings().run
    return _launchable(startup_default(device_session(), run.target, run.device))
