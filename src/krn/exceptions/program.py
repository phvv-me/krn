import ctypes
import hashlib
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import field
from functools import cached_property

import numpy as np

from .._internals.dataclass import value
from ..errors import LaunchOrigin
from .group import located
from .host import deliver
from .records import ErrorBuffer
from .sites import ErrorSiteTable
from .table import ErrorClassTable


@value
class ProgramErrors:
    """The classes, raise sites and record width of one kernel, and whether its lanes cooperate as a block (tiled);
    digest identifies them for a backend's program cache."""

    kernel: str
    classes: ErrorClassTable
    sites: ErrorSiteTable
    slots: int
    tiled: bool

    @cached_property
    def digest(self) -> str:
        """The sha256 of the sites, classes and tiling, which the emitted text alone does not identify."""
        return hashlib.sha256(f"{self.sites.dumps()}\n{self.classes.dumps()}\n{self.tiled}".encode()).hexdigest()

    def buffer(self, capacity: int) -> ErrorBuffer:
        """An empty buffer of `capacity` records of this kernel's width."""
        return ErrorBuffer(capacity=capacity, slots=self.slots)

    def settle(self, memory: np.ndarray, origin: Callable[[], LaunchOrigin] | None = None) -> Exception | None:
        """The exception a launch whose buffer is `memory` raises: None, its one failure, or a KernelErrorGroup."""
        if not memory[:8].view(np.uint32).any():
            return None
        buffer = ErrorBuffer.of(memory, self.slots)
        events, counts = buffer.read(memory, self.sites)
        failure = deliver(self.classes, events, counts, kernel=self.kernel, capacity=buffer.capacity, tiled=self.tiled)
        if failure is None or origin is None:
            return failure
        return located(failure, origin())


@value
class PendingLaunch:
    """A launch whose completion is not observed yet: its errors, the buffer it wrote, its origin and what a failure
    runs. `release` gives the device memory of the buffer back once it is read, so the launch owns it until then."""

    errors: ProgramErrors
    memory: np.ndarray
    origin: Callable[[], LaunchOrigin] | None = None
    on_failure: list[Callable[[Exception], None]] = field(default_factory=list)
    release: Callable[[], None] | None = None
    header: ctypes.c_uint64 | None = None

    def settle(self) -> Exception | None:
        """This launch's exception, after each `on_failure` callback has been given it. The buffer is released once it
        has been read, whatever the outcome."""
        quiet = self.header is not None and not self.header.value
        try:
            failure = None if quiet else self.errors.settle(self.memory, self.origin)
        finally:
            if self.release is not None:
                self.release()
        if failure is not None:
            for callback in self.on_failure:
                callback(failure)
        return failure


def settle_all(pending: Sequence[PendingLaunch]) -> Exception | None:
    """The one failure of these launches in launch order, None when none failed, or an ExceptionGroup of several."""
    return _failure_of([failure for launch in pending if (failure := launch.settle()) is not None], "launches")


class ExpectedLaunches:
    """The launches of one stream whose error buffers no marker has settled yet, oldest first. A marker covers every
    launch expected before it, so settling through a marker settles each launch once, in launch order, and forgets it.
    A marker the device passed with nothing waiting on it settles its launches too, so their buffers return, and keeps
    what they raised for the next settle that covers them.
    """

    def __init__(self) -> None:
        self._launches: deque[tuple[int, PendingLaunch]] = deque()
        self._failed: deque[tuple[int, Exception]] = deque()
        self._expected = 0
        self._lock = threading.Lock()

    def expect(self, launch: PendingLaunch) -> None:
        with self._lock:
            self._expected += 1
            self._launches.append((self._expected, launch))

    def cover(self) -> int:
        """The number of the newest launch expected so far: what a marker recorded now covers."""
        with self._lock:
            return self._expected

    def passed(self, covered: int) -> None:
        """Settle the launches up to `covered`, which the device has finished, with no observer to raise to.

        Each gives its buffer back, and a failure is kept for the `settle` that next covers its launch."""
        with self._lock:
            due: list[tuple[int, PendingLaunch]] = []
            while self._launches and self._launches[0][0] <= covered:
                due.append(self._launches.popleft())
        settled = ((number, launch.settle()) for number, launch in due)
        failed = [(number, failure) for number, failure in settled if failure is not None]
        with self._lock:
            self._failed.extend(failed)

    def settle(self, covered: int) -> Exception | None:
        """The failure of the unsettled launches up to `covered`, in launch order, settled and forgotten."""
        self.passed(covered)
        with self._lock:
            failures: list[Exception] = []
            while self._failed and self._failed[0][0] <= covered:
                failures.append(self._failed.popleft()[1])
        return _failure_of(failures, "launches")


def _failure_of(failures: Sequence[Exception], unit: str) -> Exception | None:
    """What these failures raise together.

    The one failure bare, None when there are none, or an ExceptionGroup of the several `unit` that failed."""
    if len(failures) == 1:
        return failures[0]
    if not failures:
        return None
    return ExceptionGroup(f"{len(failures)} {unit} failed", failures)
