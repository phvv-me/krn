import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import fields, is_dataclass
from fractions import Fraction
from functools import cached_property, partial
from importlib import import_module
from operator import index, is_not
from types import TracebackType
from typing import TYPE_CHECKING, ClassVar, Self, overload
from typing import Literal as L

import numpy as np

from .._devices.placement import Placement, Selection, select, startup_default
from .._devices.session import DeviceSession
from ..backends import Backend
from ..compiler.dtypes import Dtype as ElementDtype
from ..constants import KERNELS
from ..errors import BackendUnavailable, DeviceError, ProbeError, Span, TargetError
from ..facts.targets import Target
from ..frontend.geometry import Blocks, Items, Tiles
from ..frontend.memory import SupportsDLPack, Tensor
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..hw.enums import DeviceKind, Vendor
from ..hw.system import System
from ..types.numbers.scalar import Scalar
from . import held_calls
from .budget import BoundedMap
from .settings import current_settings, retained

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
    """A point in a stream's order, which one thread resolves once, with the error of the work before it."""

    @abstractmethod
    def _finish(self) -> None:
        """Block until the work before the event is done, and raise what the device reports of it."""

    @property
    def error(self) -> BaseException | None:
        """The device's report on the work before this event, once done. None when that work succeeded."""
        return self._error

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._done = False
        self._error: BaseException | None = None

    def done(self) -> bool:
        """Whether the work before the event is done, without blocking."""
        return self._done

    def resolve(self, error: BaseException | None = None) -> None:
        """Mark the event done and run its subscribers on this thread. Only the first call has an effect."""
        with self._lock:
            if self._done:
                return
            self._done, self._error = True, error
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            try:
                callback()
            except Exception:
                log.exception("a subscriber of %s failed", type(self).__name__)

    def settle(self) -> None:
        """Block until the work before this event is finished, then resolve the event with what the device reported."""
        if self._done:
            return
        try:
            self._finish()
        except BaseException as failure:
            log.debug("device completion failed", exc_info=True)
            self.resolve(failure)
        else:
            self.resolve()

    def subscribe(self, callback: Callable[[], None]) -> bool:
        """Run `callback` once on the thread that resolves the event, or return True where it is resolved already."""
        with self._lock:
            if not self._done:
                self._callbacks.append(callback)
                return False
        return True

    def wait(self, timeout: float | None = None) -> None:
        """Block the calling thread until the event completes, then raise the error of its work, if any.

        A signal such as Ctrl-C still reaches the thread, since another one waits in the driver."""
        arrived = threading.Event()
        if not self.subscribe(arrived.set) and not arrived.wait(timeout):
            raise TimeoutError(f"event not completed after {timeout} seconds")
        if (error := self.error) is not None:
            raise error


class Stream(ABC):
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
        return None

    def note_traps(self, name: str, sites: tuple[Span, ...]) -> None:
        """Record the breakpoint sites of a launched kernel, which a device fault of its launches explains. A stream
        that cannot fault keeps none."""
        return None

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


current_stream: ContextVar[Stream | None] = ContextVar("krn_current_stream", default=None)
_tokens: ContextVar[tuple[Token[Stream | None], ...]] = ContextVar("krn_stream_tokens", default=())


class Graph[**P](ABC):
    """Recorded launches that one call replays on the device's launch stream, with the arguments they were recorded
    with and no others."""

    kind: ClassVar[str]

    @abstractmethod
    def _queue(self, *args: P.args, **kwargs: P.kwargs) -> None:
        """Queue one replay on the device's launch stream."""

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        held_calls.spoil()
        recorded, named = self._recorded
        if (
            len(args) != len(recorded)
            or any(map(is_not, args, recorded, strict=True))
            or kwargs.keys() != named.keys()
            or any(kwargs[name] is not named[name] for name in kwargs)
        ):
            raise TargetError(
                f"rebinding the arguments of a {self.kind} graph",
                self._arch,
                f"a {self.kind} graph replays the arguments it was recorded with",
                "record a new graph for the new arguments with device.graph(fn, *args)",
            )
        self._queue(*args, **kwargs)

    def __init__(self, arch: str, *args: P.args, **kwargs: P.kwargs) -> None:
        self._arch, self._recorded = arch, (args, kwargs)


class Device(ABC):
    """One GPU of this process: its hardware facts (`adapter`), its alias in that session, and the runtime
    state its launches use. An NVIDIA GPU is a `CUDADevice`."""

    default_backend: ClassVar[Backend]

    def __init__(self, adapter: Adapter, alias: int) -> None:
        self.adapter, self.alias = adapter, alias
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
    def shares_host(self) -> bool:
        """Whether this device's kernels read host arrays in place (`Adapter.shares_host`), so a NumPy argument is a
        view of the caller's memory instead of a copy."""
        return self.adapter.shares_host

    def share[E: Scalar](self, array: np.ndarray, element: type[E], *, write: bool) -> Tensor[E] | None:
        """A tensor over `array` itself, of its shape and of dtype `element`, which a kernel may store to with `write`.

        None where the array must be copied instead: the device reads host memory only across a bus, or the array does
        not lie in memory as a tensor of that type does."""
        return None

    def __enter__(self) -> Self:
        """Make this the device of the running thread or task, which `device()` returns while the scope is open. Leaving
        restores the scope that was current before."""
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

    @abstractmethod
    def stream(self) -> Stream: ...

    @abstractmethod
    def _upload[E: Scalar, R: Rank](self, array: np.ndarray, *, packed: bool = False) -> Tensor[E, R]:
        """A device copy of a host array, with the element type of the array and its strides. The copy is enqueued on
        the launch stream, not awaited, and the device keeps the host array alive until the copy completes."""

    def _import_dlpack[E: Scalar](self, source: SupportsDLPack, dtype: type[E], *, write: bool = False) -> Tensor[E]:
        """A tensor over the device memory of a DLPack producer, which a kernel may store to with `write`."""
        raise TargetError(
            "a DLPack import",
            self.target.arch,
            f"{self.token} has no zero-copy import yet",
            "copy the array with krn.tensor(x, device=...)",
        )

    @abstractmethod
    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        """Enqueue the copy of a device tensor back into the host array `_upload` copied it from, on the launch stream
        after the work queued before it, and return the event that says it is done."""

    def launcher[**P, R](
        self,
        kernel: Kernel[P, R],
        launch: Launch | None = None,
        type_arguments: Mapping[str, ElementDtype] | None = None,
    ) -> Launcher[P]:
        """Compile on first use and cache by specialization, on the backend that runs this device's launches. With no
        launch, infer geometry on every call."""
        backend = self.default_backend
        types = tuple(sorted((type_arguments or {}).items(), key=lambda item: item[0]))
        key = (backend, kernel, launch, types, current_settings().key)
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
    def _empty[T: Scalar](self, dtype: type[T], *shape: int) -> Tensor[T]:
        """Uninitialized dense memory of `shape`. One length gives a vector and two a matrix."""
        tensor = self._maker(dtype, *(dims := tuple(map(index, shape))))()
        held_calls.allocated(tensor, dtype, dims)
        return tensor

    @abstractmethod
    def _maker(self, dtype: type[Scalar], *shape: int) -> Callable[[], Tensor]:
        """What makes the tensor of one `_empty` call, with the work that does not change between calls done now, so a
        held call allocates with it at each replay."""

    def graph[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """Record every launch `fn(*args, **kwargs)` makes, once. Replaying the graph needs no Python per launch."""
        raise TargetError(
            "graph replay",
            self.target.arch,
            f"the {self.default_backend.name} backend records no graph yet",
            "launch the kernels on a stream in order",
        )

    @abstractmethod
    def record(self) -> Event:
        """An event for everything queued so far on every stream of the device, not only the calling task's."""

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


def device_session() -> DeviceSession:
    """The devices of this machine, detected on first use and shared by every thread."""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = DeviceSession.discover(System(), _build_device)
        return _SESSION


def _build_device(adapter: Adapter, alias: int) -> Device:
    """The device of an adapter, by the class its vendor's module names.

    Only that module is imported, so a program that never touches a card loads no runtime of one."""
    name = f"{adapter.name} ({adapter.token})"
    instead = "Instead, launch on a device of `krn.devices()`."
    module = HOST_MODULE if adapter.kind is DeviceKind.CPU else VENDOR_MODULES.get(adapter.vendor)
    if module is None:
        raise BackendUnavailable(f"{name}: krn has no backend for {adapter.vendor.name} GPUs. {instead}")
    try:
        made = import_module(module).DEVICE
        if (reason := made.default_backend.unavailable_reason()) is not None:
            raise BackendUnavailable(reason)
        return made(adapter, alias)
    except (ImportError, AttributeError) as error:
        extra = f"krn[{adapter.vendor.name.lower()}]"
        raise BackendUnavailable(f"{name}: {module} cannot load: {error}. Install {extra}. {instead}") from error
    except (BackendUnavailable, TypeError) as error:
        log.warning("%s cannot be opened, so `krn.devices()` leaves it out: %s", name, error)
        raise BackendUnavailable(f"{name}: {error}. {instead}") from error


def device(selector: int | str | None = None) -> Device:
    """Without a selector, the default device kernels launch on: the usable GPU of the lowest runtime ordinal. A machine
    with none raises a DeviceLookupError that says why."""
    if selector is None:
        return Device.current()
    return device_session().device(selector)


def devices() -> Iterator[Device]:
    """Each device krn can launch on here, in index order: every GPU whose backend loads. An adapter no backend launches
    is not listed."""
    yield from device_session().devices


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
        backend=chosen.device.default_backend.name,
    )


def _choose(arguments: Iterable[HostArgument], explicit: Device | None) -> Selection:
    return select(
        launch=explicit, scope=current_device.get(), residents=argument_owners(arguments), default=default_device()
    )


@retained
def default_device() -> Device:
    """The device the run device pins, else the one the run target names, else the session's default."""
    run = current_settings().run
    return startup_default(device_session(), run.target, run.device)
