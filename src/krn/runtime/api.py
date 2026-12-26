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
from operator import index
from types import TracebackType
from typing import TYPE_CHECKING, ClassVar, NoReturn, Self, overload
from typing import Literal as L

import numpy as np

from .._devices.allocation import Route
from .._devices.facts import Telemetry
from .._devices.placement import Placement, Selection, select, startup_default
from .._devices.session import DeviceSession
from ..backends import Backend
from ..compiler.dtypes import Dtype as ElementDtype
from ..constants import KERNELS
from ..debug import Described
from ..errors import BackendUnavailable, DeviceError, ProbeError, Span, StaleDeviceError, TargetError
from ..facts.targets import Dtype, Feature, Target
from ..frontend.geometry import Blocks, Items, Tiles
from ..frontend.memory import SupportsDLPack, Tensor, Vector
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..hw.devices.capabilities import Capabilities
from ..hw.enums import DeviceKind, Vendor
from ..hw.system import System
from ..types.numbers.floating import FloatingPoint, Selector
from ..types.numbers.scalar import Scalar
from . import held_calls
from .budget import BoundedMap
from .settings import Settings, current_settings, retained

COUNT_MAX = 2**31 - 1

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..exceptions import PendingLaunch
    from ..frontend.kernel import Kernel
    from .launcher import Launcher

type Launch = Items | Blocks | Tiles
type HostArgument = (
    Tensor
    | np.ndarray
    | np.generic
    | Scalar
    | int
    | float
    | complex
    | Fraction
    | DataclassInstance
    | Kernel
    | partial
    | str
    | None
)
type Returned = np.ndarray | Tensor | tuple[np.ndarray | Tensor, ...] | None

log = logging.getLogger(__name__)


class Event(ABC):
    """A point in a stream's order. Awaiting it suspends the awaiting task only; `done()` never blocks."""

    @abstractmethod
    def done(self) -> bool: ...

    @abstractmethod
    def subscribe(self, callback: Callable[[], None]) -> bool:
        """Run once on the resolving thread; return True if already resolved without retaining the callback."""

    @property
    @abstractmethod
    def error(self) -> BaseException | None:
        """The device's report on the work before this event, once done. None when that work succeeded."""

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
        except RuntimeError:
            log.debug("event completed after its event loop closed")

    def _deliver(self, future: asyncio.Future[None]) -> None:
        error = self.error
        if future.done():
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

    device_timing: ClassVar[bool] = False

    @property
    @abstractmethod
    def device(self) -> Device:
        """The device whose work this stream queues; a backend's stream returns its own device type."""

    @property
    def capturing(self) -> bool:
        """Is a graph being captured on this stream? Libraries must not plan, allocate or sync while it is."""
        return False

    @abstractmethod
    def keep_launch(self, name: str, arguments: tuple[HostArgument, ...], nbytes: int = 0) -> None:
        """Hold a launch's arguments until a marker after it has completed; the device reads them until then. `nbytes`
        is what a launch that allocates at each call holds, which brings the next marker forward."""

    def keep_writer(self, name: str, arguments: tuple[HostArgument, ...], index: int) -> None:
        """Mark one written operand and hold the whole launch through completion."""
        self.produced((arguments[index],))
        self.keep_launch(name, arguments)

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
        marker: a sync, an event wait or a host read of a tensor the launch wrote does so and raises the failure."""

    @abstractmethod
    def produced(self, arguments: Iterable[HostArgument]) -> None:
        """Make this stream the producer of every tensor the arguments pass, since a launch on it may have written them.
        A read of such a tensor on another stream then waits for this one."""

    @abstractmethod
    def record(self) -> Event: ...

    @abstractmethod
    def wait(self, event: Event) -> None:
        """Make later work on this stream wait for an event of another stream, without blocking the host."""

    def sync(self) -> None:
        """Block until the work queued so far on this stream has run, then raise the failures of its launches."""
        try:
            self.record().wait()
        finally:
            self.release()

    def keep(self, *held: Tensor | np.ndarray) -> None:
        """Hold these objects until the work enqueued before this call completes. A library calls it right after it
        enqueues, with its operands and its workspace, so they outlive the device's reads of them. Their bytes count
        toward the next marker, since a call that allocates its result holds a new one each time."""
        held_calls.spoil()
        nbytes = sum(each.nbytes if isinstance(each, np.ndarray) else each.view.span_bytes for each in held)
        self.keep_launch("library", held, nbytes)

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
    """Recorded launches that replay with one call per graph, typed by the function they were recorded from."""

    @abstractmethod
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        """Replay with new arguments. The checker verifies them against the recorded function."""

    @abstractmethod
    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Event: ...


class Device(ABC):
    """One GPU of one discovery generation: its hardware facts (`adapter`), its alias in that session, and the runtime
    state its launches use. A GPU that no backend launches on is an `UnlaunchedDevice`; an NVIDIA GPU is a `CUDADevice`.
    """

    default_backend: ClassVar[Backend]
    _settings_override: Settings | None = None

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        self.adapter, self.alias, self.generation = adapter, alias, generation
        self._launchers: BoundedMap[Hashable, Launcher[...]] = BoundedMap(KERNELS)
        self._launchers_lock = threading.Lock()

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

    @cached_property
    def target(self) -> Target:
        """What this device's kernels compile for: its architecture's row, corrected by its driver.

        ProbeError when its architecture and PCI product match no row krn has."""
        if (target := self.adapter.target) is None:
            raise ProbeError(
                f"{self.adapter.name} has no compile target: its architecture and PCI product match no row krn has",
                "Use a device of krn.devices(), which names its target",
            )
        return target

    @property
    @abstractmethod
    def refusal(self) -> str | None:
        """Why no backend launches on this device, with the remedy. None when one does."""

    @cached_property
    def capabilities(self) -> Capabilities:
        """What this device can do, as one table: kind, memory model, limits, features and element types."""
        return Capabilities(adapter=self.adapter)

    @property
    def shares_host(self) -> bool:
        """Whether this device's kernels read host arrays in place (`Adapter.shares_host`), so a NumPy argument is a
        view of the caller's memory instead of a copy."""
        return self.adapter.shares_host

    def share[E: Scalar](self, array: np.ndarray, element: type[E], *, write: bool) -> Tensor[E] | None:
        """A tensor over `array` itself, of its shape and of dtype `element`, for a device that reads it in place.

        None where the array must be copied instead: this device reads host memory only across a bus, or the array is
        misaligned, read-only where the kernel writes it (`write`), or not of the type the card holds."""
        if not (self.shares_host and array.flags.aligned):
            return None
        try:
            return self._import_dlpack(array, element, write=write)
        except (TargetError, BufferError) as refusal:
            log.debug("a host array is copied, not shared: %s", refusal)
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
        """Raise TargetError for a grid with more blocks along an axis than the device's maximum."""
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
        """A fresh reading of this device's sensors, never cached."""
        if (interval is not None and during is not None) or (every is not None and during is None):
            raise ValueError("readings takes an interval or a call to read during, and `every` only with the call")
        if every is not None and every <= 0:
            raise ValueError("every must be positive")
        if during is not None:
            started = time.perf_counter()
            sensors = self.adapter.during(during, every)
            interval = sensors.window_s or time.perf_counter() - started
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
        """A device copy of a host array, with the element type of the array and its strides. The copy is enqueued on
        the launch stream, not awaited, and the device keeps the host array alive until the copy completes."""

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
        `after` has resolved, and return the event that says it is done. Both tensors live on this device."""

    @abstractmethod
    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        """Enqueue the copy of a device tensor back into the host array `_upload` copied it from, on the launch stream
        after the work queued before it, and return the event that says it is done."""

    def _backend(self) -> Backend:
        """The backend a launch or a graph on this device runs on: the configured one, else the device's default."""
        return (self._settings_override or current_settings()).backend or self.default_backend

    def launcher[**P, R](
        self,
        kernel: Kernel[P, R],
        launch: Launch | None = None,
        type_arguments: Mapping[str, ElementDtype] | None = None,
    ) -> Launcher[P]:
        """Compile on first use and cache by specialization, on the backend that runs this device's launches. With no
        launch, infer geometry on every call."""
        backend = self._backend()
        types = tuple(sorted((type_arguments or {}).items(), key=lambda item: item[0]))
        key = (backend, kernel, launch, types, self.settings.key)
        with self._launchers_lock:
            if (launcher := self._launchers.get(key)) is None:
                launcher = self._launchers.setdefault(key, backend.launcher(self, kernel, launch, type_arguments))
            return launcher

    @overload
    def _empty[T: Scalar](self, dtype: type[T], length: int, /) -> Tensor[T, L[1]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], rows: int, columns: int, /) -> Tensor[T, L[2]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], *shape: int) -> Tensor[T]: ...
    @overload
    def _empty(self, dtype: Selector, *shape: int) -> Tensor[FloatingPoint]: ...
    def _empty[T: Scalar](self, dtype: type[T] | Selector, *shape: int) -> Tensor[T] | Tensor[FloatingPoint]:
        """Uninitialized dense memory of `shape`. One length gives a vector and two a matrix. A selector such as
        `T.fp.mmax(16)` resolves for the target."""
        self.require_current()
        tensor = self._maker(dtype, *(dims := tuple(map(index, shape))))()
        held_calls.allocated(tensor, dtype, dims)
        return tensor

    @abstractmethod
    def _maker(self, dtype: type[Scalar] | Selector, *shape: int) -> Callable[[], Tensor]:
        """What makes the tensor of one `_empty` call, with the work that does not change between calls done now, so a
        held call allocates with it at each replay."""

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

    def resident_bytes(self) -> int:
        """The memory of this device the process holds now, as its driver counts it.

        A backend whose driver counts none refuses by name."""
        raise TargetError(
            "resident_bytes",
            self.target.arch,
            f"the {type(self).__name__} driver reports no memory a process holds",
            "read the host's memory in use",
        )

    @abstractmethod
    def release_idle(self) -> None:
        """Free the idle buffers this device's pools keep for later tensors."""


current_device: ContextVar[Device | None] = ContextVar("krn_current_device", default=None)
_device_tokens: ContextVar[tuple[Token[Device | None], ...]] = ContextVar("krn_device_tokens", default=())


VENDOR_MODULES = {
    Vendor.NV: "krn._internals.nv.runtime",
    Vendor.APPLE: "krn._internals.apple.runtime",
    Vendor.AMD: "krn._internals.amd.runtime",
    Vendor.INTEL: "krn._internals.intel.runtime",
}
HOST_MODULE = "krn._internals.cpu.runtime"
_SESSION_LOCK = threading.Lock()
_SESSION: DeviceSession | None = None
_GENERATION = 0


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

    def release_idle(self) -> None:
        """A device krn cannot open holds nothing of krn's."""

    def _maker(self, dtype: type[Scalar] | Selector, *shape: int) -> NoReturn:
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
        System.forget()
        _SESSION = _discover()
        return _SESSION


def current_generation() -> int:
    """The newest discovery generation. Launches read it without the lock: a stale read only lags a rediscovery."""
    return _GENERATION


def _discover() -> DeviceSession:
    global _GENERATION
    _GENERATION += 1
    return DeviceSession.discover(System(), generation=_GENERATION, build=_build_device, host=_build_host)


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
            reason=f"{named}, which no krn backend launches on: krn has none for {adapter.vendor.name} GPUs. Its "
            "hardware facts stay readable through krn.hw. Instead, launch on a device of `krn.devices()`.",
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
    try:
        return device_class(adapter, alias, generation)
    except (BackendUnavailable, TypeError) as error:
        log.warning(
            "%s (%s) cannot be opened, so `krn.devices()` leaves it out: %s", adapter.name, adapter.token, error
        )
        return UnlaunchedDevice(
            adapter,
            alias,
            generation,
            reason=f"{named} in {module}, which cannot open it: {error}. Instead, launch on a device of "
            "`krn.devices()`.",
        )


def _launchable(device: Device) -> Device:
    """The device itself when a backend launches on it, else the BackendUnavailable that says why."""
    if (reason := device.refusal) is not None:
        raise BackendUnavailable(reason)
    return device


def device(selector: int | str | None = None) -> Device:
    """Without a selector, the default device kernels launch on: the usable GPU of the lowest runtime ordinal. A machine
    with none raises a DeviceLookupError that says why."""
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
    in, else the one device its arguments live on, else the startup default."""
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
