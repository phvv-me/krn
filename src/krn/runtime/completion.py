"""Events that one thread resolves, the waiter that settles a device's events, and the arguments a stream keeps alive.

A host thread never polls a device. An event is resolved once by the thread that reached it, and its subscribers run on
that thread, so `Event.subscribe` costs one callback and no thread per await. A GPU event is settled by its device's one
`Waiter`, which blocks on the events in the order they were watched: an event that completes behind an older one on
another stream resolves when that older one does. A launch's tensors are held by its stream until a marker after the
launch is done, so a tensor freed by the host cannot be reused while the device still reads it.

Safe completion for kernel failures, in order:
(1) a failing lane ends after it writes its record; nothing is interrupted or trapped.
(2) The host reads a launch's error buffer only after that launch's completion event.
(3) Arguments, scratch and the error buffer stay retained until that completion.
(4) A fault reported at completion (a CUDA status error from the event, a Metal command error) is delivered as that
fault and never as a kernel failure, and that launch's error buffer is not read.
(5) A lane ends early only where the barrier rules admit it.
A stream that has seen such a fault quarantines its keeper, which then releases nothing and refuses new launches.
"""

import logging
import threading
from abc import abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from queue import SimpleQueue

from ..errors import QuarantinedError
from .api import Event, HostArgument
from .retained import Retained

type Held = HostArgument | Retained  # what a stream keeps alive: host arguments and the device holds
type Kept = tuple[str, tuple[Held, ...]]  # one launch a keeper holds: its name and the arguments it keeps alive

log = logging.getLogger(__name__)
KEEP_LIMIT = 256  # launches a stream holds before it records a marker of its own, so arguments never pile up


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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._done = False
        self._error: BaseException | None = None

    def done(self) -> bool:
        return self._done

    @property
    def error(self) -> BaseException | None:
        return self._error

    def resolve(self, error: BaseException | None = None) -> None:
        """Mark the event done and run its subscribers on this thread. Only the first call has an effect.

        A subscriber that raises is logged with its traceback and the others still run: the event completed, so one
        failing callback must not strand the rest or fail the lane that resolved it.
        """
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

    def settle(self) -> None:
        """Block until the work before this event is finished, then resolve the event with what the device reported."""
        if self._done:  # a second subscriber of a watched event finds it settled already
            return
        try:
            self._finish()
        except BaseException as failure:  # no caller to raise to: the failure, host control included, is the result
            log.debug("device completion failed", exc_info=True)
            self.resolve(failure)
        else:
            self.resolve()

    @abstractmethod
    def _finish(self) -> None:
        """Block until completion and raise the device failure; used only by watched events. A completion the thread
        that reaches it resolves itself, such as a joined event, waits on its own resolution instead."""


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

    def watch(self, completion: Completion) -> None:
        self._queue.put(completion)

    def _run(self) -> None:
        while True:
            completion = self._queue.get()
            try:
                completion.settle()
            except Exception:  # the top of the thread: a subscriber's failure must not stop the waiter for other events
                log.exception("a completion subscriber failed on the device waiter")


class Keeper:
    """Named launch arguments retained until the work that reads them completes.

    A launch's arguments wait with the next marker of their stream, and a marker's arguments are released, in order,
    once that marker's event is done: by `release`, which a sync or a drain calls once it has passed the marker, or by
    the next `mark`. The tensors of a launch therefore outlive the device's use of them. Once quarantined, the device
    may still read everything it was given, so nothing is released and no launch is accepted.

    Several threads reach one keeper (a launch, a record, a sync and the device waiter), so every field is read and
    written under `_lock`. The lock is never held across a device query: `done` is asked outside it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: list[Kept] = []
        self._marks: deque[tuple[Event, list[Kept]]] = deque()
        self._refused: list[tuple[Held, ...]] = []
        self._fault: BaseException | None = None

    def quarantine(self, cause: BaseException) -> None:
        """Refuse every later launch and release nothing again. A later fault replaces the one recorded as the cause."""
        with self._lock:
            self._fault = cause

    def admit(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Refuse a launch before it is enqueued once quarantined. A refused launch's arguments are held for good, since
        work enqueued before the refusal (an upload's copy) may still read them."""
        with self._lock:
            self._refuse_if_quarantined(name, arguments)

    def keep(self, name: str, arguments: tuple[Held, ...]) -> bool:
        """Hold a launch's arguments until a marker after it completes, and say whether a marker is due.

        A marker is due once the holds no marker covers reach `KEEP_LIMIT`."""
        with self._lock:
            self._refuse_if_quarantined(name, arguments)
            self._open.append((name, arguments))
            return len(self._open) >= KEEP_LIMIT

    def release(self) -> None:
        """Release the holds of every marker the device has passed, oldest first. A sync or a drain calls it after its
        marker is done, so the launches it finished stop holding their arguments."""
        while (oldest := self._oldest()) is not None and oldest[0].done():
            with self._lock:  # popped only while it is still the oldest, since another thread may have popped it
                if self._fault is None and self._marks and self._marks[0] is oldest:
                    self._marks.popleft()

    def mark(self, event: Event) -> None:
        """Hold the open launches until `event`, after releasing the markers the device has passed. The new marker is
        checked by the next `release` or `mark`, so the holds of a launch outlive the call that records its marker, even
        when the device has already passed it."""
        self.release()
        with self._lock:
            self._marks.append((event, self._open))
            self._open = []

    def take_open(self) -> tuple[Kept, ...]:
        """Hand over the launches kept since the last marker, for an owner that replays them later.

        No marker releases them, so the owner must hold them for as long as the replay can read them."""
        with self._lock:
            taken, self._open = self._open, []
        return tuple(taken)

    def pending(self) -> tuple[str, ...]:
        """Launches awaiting completion, from unfinished markers followed by unmarked launches."""
        with self._lock:
            marks, open_launches = list(self._marks), list(self._open)
        marked = [(event, launches) for event, launches in marks if not event.done()]
        names = [name for _, launches in marked for name, _ in launches]
        return (*names, *(name for name, _ in open_launches))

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
