"""What krn tells a profiler, with no import between the two: each step of a compile on the logger `krn.compile`, and
each launch and copy no driver reports by itself on `krn.launch`. A listener adds a `logging.Handler` to one of them;
while neither has one, nothing is built."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import contextmanager
from operator import itemgetter
from time import perf_counter_ns

type Interval = tuple[int, int]

COMPILES, LAUNCHES = logging.getLogger("krn.compile"), logging.getLogger("krn.launch")
COMPILES.propagate = LAUNCHES.propagate = False
ROUND_TRIPS = 8


class Step(logging.LogRecord):
    """One step of `kernel`, handed over as it begins and completed in place when it ends, so a listener also sees what
    is running. Every time is in ns of `time.perf_counter_ns`, and `ended_ns` is 0 until the step ends.

    device: reads when the device began and ended the work, once it has; None where the host did the work itself.
    lines: of the text a compile step takes. nbytes: that a copy moves."""

    def __init__(self, log: logging.Logger, kernel: str, stage: str, lines: int, nbytes: int) -> None:
        super().__init__(log.name, logging.DEBUG, "", 0, f"{stage} {kernel}", (), None)
        self.kernel, self.stage, self.lines, self.nbytes = kernel, stage, lines, nbytes
        self.device: Callable[[], Interval] | None = None
        self.ended_ns = 0
        self.began_ns = perf_counter_ns()


@contextmanager
def announced(
    log: logging.Logger, kernel: str, stage: str, *, text: str = "", nbytes: int = 0
) -> Generator[Step | None]:
    """Tell the listeners of `log` about the step the block runs. A step inside another of its thread may leave
    `kernel` empty."""
    if not log.handlers:
        yield None
        return
    step = Step(log, kernel, stage, text.count("\n"), nbytes)
    log.handle(step)
    try:
        yield step
    finally:
        step.ended_ns = perf_counter_ns()


class Clocked(ABC):
    """A stream whose device writes its own clock between two launches."""

    @abstractmethod
    def mark(self) -> Callable[[], int]:
        """Queue a reading of the device's clock, and return what gives it once the stream has passed it."""

    def clocked(self, kernel: str, queue: Callable[[], None], *, stage: str = "kernel", nbytes: int = 0) -> None:
        """Run `queue`, which queues one launch or copy, between two readings while someone listens."""
        with announced(LAUNCHES, kernel, stage, nbytes=nbytes) as step:
            if step is None:
                queue()
                return
            began = self.mark()
            queue()
            ended = self.mark()
            step.device = lambda: (began(), ended())


def quickest[M](trip: Callable[[], M]) -> tuple[M, int]:
    """What the quickest of a few round trips to a device returned, and the host's time halfway through it, which sets
    the device's clock against the host's."""
    trips = []
    for _ in range(ROUND_TRIPS):
        began, found = perf_counter_ns(), trip()
        trips.append((perf_counter_ns() - began, began, found))
    took, began, found = min(trips, key=itemgetter(0))
    return found, began + took // 2
