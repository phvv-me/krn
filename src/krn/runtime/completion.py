import logging
import threading
import weakref
from abc import abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from queue import SimpleQueue
from typing import TYPE_CHECKING, ClassVar, Self

from .. import debug
from ..errors import QuarantinedError
from ..exceptions.program import ExpectedLaunches
from . import held_calls
from .api import Device, Event, HostArgument, Stream
from .constants import KEEP_BYTES, KEEP_LIMIT
from .launch_arguments import LaunchTensor, tensors_of
from .retained import Retained

if TYPE_CHECKING:
    from ..exceptions.program import PendingLaunch

type Held = HostArgument | Retained
type Kept = tuple[str, tuple[Held, ...]]

log = logging.getLogger(__name__)


def outcome(outcomes: Sequence[BaseException | None]) -> BaseException | None:
    """The one failure a set of streams delivers: a host-control exception first, else the failures of every stream,
    bare when there is one and as an ExceptionGroup when there are several."""
    if control := next((o for o in outcomes if isinstance(o, BaseException) and not isinstance(o, Exception)), None):
        return control
    failures = [o for o in outcomes if isinstance(o, Exception)]
    if len(failures) == 1:
        return failures[0]
    return ExceptionGroup("device sync", failures) if failures else None


class Completion(Event):
    """An event that one thread resolves once, with the error of the work before it when that work failed."""

    @abstractmethod
    def _finish(self) -> None:
        """Block until completion and raise the device failure; used only by watched events. A completion the thread
        that reaches it resolves itself, such as a joined event, waits on its own resolution instead."""

    @property
    def error(self) -> BaseException | None:
        return self._error

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._done = False
        self._error: BaseException | None = None

    def done(self) -> bool:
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
                log.exception("a completion subscriber of %s failed", type(self).__name__)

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
        with self._lock:
            if not self._done:
                self._callbacks.append(callback)
                return False
        return True

    def wait(self, timeout: float | None = None) -> None:
        """Block the calling thread until the event completes, then raise the error of its work, if any."""
        arrived = threading.Event()
        if not self.subscribe(arrived.set) and not arrived.wait(timeout):
            raise TimeoutError(f"event not completed after {timeout} seconds")
        if (error := self.error) is not None:
            raise error


class Marker(Completion):
    """A point in a `QueuedStream`, which settles the launches the stream expected before it.

    Those launches are counted before the driver's own marker is queued, so none queued after it settles early. A
    subscriber to a marker not yet done hands it to the thread of its device that settles completions."""

    fault: ClassVar[type[Exception]]

    @abstractmethod
    def _reach(self) -> None:
        """Block until the device has passed this marker, or raise the driver's error."""

    @abstractmethod
    def _since(self, earlier: Self) -> float:
        """The milliseconds the device clock counted from `earlier`, which has completed as this marker has."""

    @property
    def error(self) -> BaseException | None:
        """The failure this event delivers. A launch's failure is taken by the first wait, await or read of the event,
        so a second observer passes; a device fault stays, since the stream is quarantined behind it."""
        with self._lock:
            error = self._error
            if not isinstance(error, self.fault):
                self._error = None
            return error

    def __init__(self, stream: QueuedStream) -> None:
        super().__init__()
        self._expected, self._keeper, self._waiter = stream.expected, stream.keeper, stream.waiter
        self.covered = stream.expected.cover()

    def _finish(self) -> None:
        """Block until the work before this event is done, then raise the failure its launches report.

        A driver error is a fault: the stream is quarantined and no error buffer is read, since the device may still
        write to them."""
        try:
            self._reach()
        except self.fault as fault:
            self._keeper.quarantine(fault)
            raise
        if (failure := self._expected.settle(self.covered)) is not None:
            raise failure

    def clean(self) -> bool:
        """Whether the device passed this marker without a fault, so the launches it covers may settle."""
        return True

    def elapsed_since(self, earlier: Event) -> float:
        if not isinstance(earlier, type(self)):
            raise TypeError(f"a {type(self).__name__} measures time from another, not from a {type(earlier).__name__}")
        if not (self.done() and earlier.done()):
            raise RuntimeError("elapsed_since needs two events that have completed")
        return self._since(earlier)

    def subscribe(self, callback: Callable[[], None]) -> bool:
        done = super().subscribe(callback)
        if not done:
            self._waiter.watch(self)
        return done


class DueMarkers[M: Marker]:
    """The markers a stream records each time its keeper comes due.

    Recording one first settles the launches of those the device has passed, since nothing waits on them: a loop that
    never syncs through krn would otherwise keep every launch's error buffer. A failure they hold waits for the next
    sync, wait or read."""

    def __init__(self, passed: Callable[[int], None]) -> None:
        self._passed = passed
        self._due: deque[M] = deque()
        self._lock = threading.Lock()

    def mark(self, record: Callable[[], M]) -> None:
        with self._lock:
            while self._due and self._due[0].done():
                if (marker := self._due.popleft()).clean():
                    self._passed(marker.covered)
            self._due.append(record())


class HostResolved(Completion):
    """A completion the host thread that reaches it resolves itself, with no driver event of its own: a settle waits
    for that resolution."""

    def _finish(self) -> None:
        self.wait()


class Joined(HostResolved):
    """The work queued so far on several streams: it resolves once each stream's marker has, and fails with their
    failures together."""

    @property
    def members(self) -> tuple[Event, ...]:
        """The marker of each stream this join covers, in the order they were joined."""
        return self._markers

    def __init__(self, markers: Sequence[Event]) -> None:
        super().__init__()
        self._markers, self._left = tuple(markers), len(markers)
        if not self._markers:
            self.resolve()
        for marker in self._markers:
            if marker.subscribe(self._arrived):
                self._arrived()

    def _arrived(self) -> None:
        with self._lock:
            self._left -= 1
            last = self._left == 0
        if last:
            self.resolve(outcome([marker.error for marker in self._markers]))

    def elapsed_since(self, earlier: Event) -> float:
        raise TypeError("a joined event covers several streams, which have no clock: time the events of one stream")


class StreamSet[S: Stream]:
    """The streams a device opened besides its default one, listed under a lock, so a stream that one thread opens
    while another lists them never changes the set during the listing."""

    def __init__(self) -> None:
        self._streams: weakref.WeakSet[S] = weakref.WeakSet()
        self._lock = threading.Lock()

    def __iter__(self) -> Iterator[S]:
        with self._lock:
            return iter(tuple(self._streams))

    def __len__(self) -> int:
        with self._lock:
            return len(self._streams)

    def add(self, stream: S) -> None:
        with self._lock:
            self._streams.add(stream)


def sync_streams(streams: Sequence[Stream]) -> None:
    """Wait for all stream markers and release completed launches even if a kernel failed."""
    try:
        Joined([stream.record() for stream in streams]).wait()
    finally:
        for stream in streams:
            stream.release()


class Passed(HostResolved):
    """A marker the host resolves itself once it has waited for the whole device: no driver event, since the device
    has passed every launch queued before the wait."""

    def elapsed_since(self, earlier: Event) -> float:
        raise TypeError("a host marker has no clock: time the events of one stream")


class Waiter:
    """The one thread of a device that settles its completions, in the order they were watched."""

    def __init__(self, name: str) -> None:
        self._queue: SimpleQueue[Completion] = SimpleQueue()
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def _run(self) -> None:
        while True:
            completion = self._queue.get()
            try:
                completion.settle()
            except Exception:
                log.exception("a completion subscriber failed on the device waiter")

    def watch(self, completion: Completion) -> None:
        self._queue.put(completion)


class Keeper:
    """Named launch arguments retained until the work that reads them completes."""

    def __init__(self, allocated: Callable[[], int] = int, *, allocation_window: int = KEEP_BYTES) -> None:
        """Request a completion marker after a window of device allocations."""
        self._window = allocation_window
        self._lock = threading.Lock()
        self._open: list[Kept] = []
        self._bytes = 0
        self._allocated, self._marked = allocated, allocated()
        self._marks: deque[tuple[Event, list[Kept]]] = deque()
        self._refused: list[tuple[Held, ...]] = []
        self._fault: BaseException | None = None

    def _oldest(self) -> tuple[Event, list[Kept]] | None:
        with self._lock:
            return self._marks[0] if self._fault is None and self._marks else None

    def _refuse_if_quarantined(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Raise the refusal of a launch once quarantined. The caller holds the lock."""
        if self._fault is not None:
            self._refused.append(arguments)
            raise QuarantinedError(
                f"launch {name} refused: its stream is quarantined after a device fault"
            ) from self._fault

    def admit(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Refuse a launch before it is enqueued once quarantined. A refused launch's arguments are held for good, since
        work enqueued before the refusal (an upload's copy) may still read them. The lock is taken only once a fault is
        seen: a launch that reads no fault was admitted before any, as it would have been a moment earlier."""
        if self._fault is not None:
            with self._lock:
                self._refuse_if_quarantined(name, arguments)

    def keep(self, name: str, arguments: tuple[Held, ...], nbytes: int = 0) -> bool:
        """Hold a launch's arguments until a marker after it completes, and say whether a marker is due: after
        `KEEP_LIMIT` launches, once the launches that name the bytes they hold (`nbytes`) hold `KEEP_BYTES`, or once
        the device reaches its allocation window. The last bounds a loop that launches into a new
        tensor each time: its held outputs are what the device allocated (600 launches into new 16 MiB tensors peaked
        at 8.6 GiB on the M4 Pro before it, 2026-11-29). A launch that holds nothing takes no lock: only its name
        waits, for whichever marker comes next."""
        if not arguments:
            (waiting := self._open).append((name, arguments))
            return len(waiting) >= KEEP_LIMIT
        with self._lock:
            if self._fault is not None:
                self._refuse_if_quarantined(name, arguments)
            self._open.append((name, arguments))
            self._bytes += nbytes
            return (
                len(self._open) >= KEEP_LIMIT
                or self._bytes >= KEEP_BYTES
                or self._allocated() - self._marked >= self._window
            )

    def mark(self, event: Event) -> None:
        """Hold the open launches until `event`, after releasing the markers the device has passed."""
        self.release()
        with self._lock:
            self._marks.append((event, self._open))
            self._open, self._bytes, self._marked = [], 0, self._allocated()

    def pending(self) -> tuple[str, ...]:
        """Launches awaiting completion, from unfinished markers followed by unmarked launches."""
        with self._lock:
            marks, open_launches = list(self._marks), list(self._open)
        marked = [(event, launches) for event, launches in marks if not event.done()]
        names = [name for _, launches in marked for name, _ in launches]
        return (*names, *(name for name, _ in open_launches))

    def quarantine(self, cause: BaseException) -> None:
        """Refuse every later launch and release nothing again. A later fault replaces the one recorded as the cause."""
        with self._lock:
            self._fault = cause

    def release(self) -> None:
        """Release the holds of every marker the device has passed, oldest first. A sync or a drain calls it after its
        marker is done, so the launches it finished stop holding their arguments."""
        while (oldest := self._oldest()) is not None and oldest[0].done():
            with self._lock:
                if self._fault is None and self._marks and self._marks[0] is oldest:
                    self._marks.popleft()

    def take_open(self) -> tuple[Kept, ...]:
        """Hand over the launches kept since the last marker, for an owner that replays them later."""
        with self._lock:
            taken, self._open, self._bytes, self._marked = self._open, [], 0, self._allocated()
        return tuple(taken)


class QueuedStream[D: Device, M: Marker](Stream):
    """An in-order queue whose device runs a launch after the call returns.

    The device reads a launch's arguments until then, so the stream holds them until a marker after the launch has
    passed, and the launch's error buffer until that marker settles it."""

    @abstractmethod
    def _follow(self, event: M) -> None:
        """Make later work on this stream wait for `event`, without blocking the host."""

    @property
    def device(self) -> D:
        return self._device

    def __init__(
        self, device: D, marker: type[M], held_bytes: Callable[[], int], waiter: Waiter, window: int = KEEP_BYTES
    ) -> None:
        """marker: records itself on the stream it is made with. held_bytes: `Keeper` bounds the holds by it."""
        self._device, self._marker, self.waiter = device, marker, waiter
        self.expected = ExpectedLaunches()
        self.keeper = Keeper(held_bytes, allocation_window=window)
        self._due: DueMarkers[M] = DueMarkers(self.expected.passed)
        debug.watch(self)

    def _mark_due(self) -> None:
        if not self.capturing:
            self._due.mark(self.record)

    def _marked(self, event: M) -> M:
        """`event`, which releases the holds of the launches before it once it is done."""
        if not self.capturing:
            self.keeper.mark(event)
        return event

    def admit(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Refuse a launch before it is enqueued once its stream is quarantined."""
        self.keeper.admit(name, arguments)

    def expect(self, launch: PendingLaunch) -> None:
        self.expected.expect(launch)

    def follow(self, tensor: LaunchTensor) -> None:
        """Make later work on this stream wait for the last write to `tensor` on another."""
        if (writer := tensor.producer) is not None and writer is not self:
            self.wait(writer.record())

    def keep_launch(self, name: str, arguments: tuple[Held, ...], nbytes: int = 0) -> None:
        """Hold a launch's arguments until a marker after it completes.

        A vendor whose queue hands memory to its next tensor in order leaves out the tensors of that memory."""
        if self.keeper.keep(name, arguments, nbytes):
            self._mark_due()

    def pending_launches(self) -> tuple[str, ...]:
        return self.keeper.pending()

    def produced[A](self, arguments: Iterable[A]) -> None:
        """Every launch passes here, so a tensor's storage is written without the frame of its property."""
        for argument in arguments:
            if isinstance(argument, LaunchTensor):
                argument._storage.producer = self
            else:
                for tensor in tensors_of(argument):
                    tensor.producer = self

    def quarantine(self, fault: Exception) -> None:
        """Refuse every later launch on this stream: its device faulted, and the fault is the cause."""
        self.keeper.quarantine(fault)

    def record(self) -> M:
        return self._marked(self._marker(self))

    def release(self) -> None:
        self.keeper.release()

    def take_kept(self) -> tuple[Held, ...]:
        """The holds a capture kept since it began, for the graph that replays them."""
        return tuple(held for _, arguments in self.keeper.take_open() for held in arguments)

    def wait(self, event: Event) -> None:
        held_calls.spoil()
        if isinstance(event, Joined):
            for member in event.members:
                self.wait(member)
        elif isinstance(event, self._marker):
            self._follow(event)
        else:
            raise TypeError(
                f"a {type(self).__name__} waits for a {self._marker.__name__}, not for a {type(event).__name__}"
            )
