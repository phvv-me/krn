"""What a protocol run times. `Synchronized` times a Python callable on the host clock, with the device's synchronize
around the call and the thermal guard of its device, so every language on one device waits on the same rule. `Rotation`
takes the callees of one version's input sets in turn."""

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from ._values import value
from .protocol import Conditions, Flush

if TYPE_CHECKING:
    from .timers import Timer


@value
class Timing:
    """One synchronized call: the host time from issue to completion, and the device busy time where the callee
    timed the call on the device, else None."""

    host_ns: int
    device_ns: int | None = None


@value
class Metered:
    """Energy, clock sampling method and power-off share for one window."""

    joules: float | None
    clock_mhz: float | None
    off_share: float | None
    clock_mode: str | None = None


class Guard(ABC):
    """The cooling rule of one device. `cool` returns once the device may take a sample, `observe` records what the
    device shows just after a timed call, `conditions` reports what the samples ran in, and `meter` reads the device's
    counters over a stretch of work."""

    @abstractmethod
    def cool(self) -> None:
        """Return once the device is under its limit."""

    @abstractmethod
    def observe(self) -> None:
        """Record what the device shows just after a timed call."""

    @abstractmethod
    def conditions(self) -> Conditions:
        """What the device was doing around the samples so far."""

    def meter[T](self, work: Callable[[], T]) -> tuple[T, Metered | None]:
        """The answer of `work` and what the device's counters read over it, None for a device that has none."""
        return work(), None


class Callee[Out](ABC):
    """One callable under the protocol. `cool` waits until the device is under its guard, `flush` shapes the caches for
    the next sample, `call` runs the callable to completion, `observe` reads the device after a timed call, and
    `outputs` returns what its last call made. A callee without a guard never waits and reports default conditions."""

    def __init__(self, guard: Guard | None = None) -> None:
        self._guard = guard

    @property
    @abstractmethod
    def device_timed(self) -> bool:
        """Whether a call reports device time, which requires a device timer."""

    @property
    @abstractmethod
    def flush_bytes(self) -> int | None:
        """The bytes this callee's flush covers, None where a child process flushes on its own."""

    @property
    @abstractmethod
    def flush_kind(self) -> Flush:
        """What this callee's flush does to the caches."""

    @property
    def clock(self) -> tuple[Timer, Callable[[], None]] | None:
        """The timer that flushes before each sample and the call that waits for the work, None for a child."""
        return None

    @property
    def guard_name(self) -> str | None:
        """The class of the guard that waits or reads the device between samples, None for none."""
        return None if self._guard is None else type(self._guard).__name__

    @abstractmethod
    def flush(self) -> None:
        """Shape the caches for the next sample."""

    @abstractmethod
    def batch(self, calls: int) -> int | None:
        """The host time of `calls` back-to-back calls, synchronized before the first and after the last.

        None for a callee that cannot batch."""

    @abstractmethod
    def call(self, *, device: bool) -> Timing:
        """Run the callable once to completion. `device` asks for the device time, which is read in its own run."""

    @abstractmethod
    def outputs(self) -> Out:
        """What the last call produced."""

    @abstractmethod
    def close(self) -> None:
        """Release what this callee holds."""

    def cool(self) -> None:
        if self._guard is not None:
            self._guard.cool()

    def observe(self) -> None:
        if self._guard is not None:
            self._guard.observe()

    def conditions(self) -> Conditions:
        return Conditions() if self._guard is None else self._guard.conditions()

    def meter[T](self, work: Callable[[], T]) -> tuple[T, Metered | None]:
        """The answer of `work` and what the device's counters read over it, None with no guard or no counter."""
        return (work(), None) if self._guard is None else self._guard.meter(work)


class Synchronized(Callee[None]):
    """A Python callable on the host clock, timed on `timer`: the timer synchronizes before the clock starts and after
    it stops, so the clock reads the call once the queued work is done. It has no device series; see `device_timed`."""

    def __init__(
        self,
        fn: Callable[[], None],
        timer: Timer,
        *,
        synchronize: Callable[[], None] | None = None,
        guard: Guard | None = None,
    ) -> None:
        super().__init__(guard)
        self._fn = fn
        self._timer = timer
        self._synchronize = timer.synchronize if synchronize is None else synchronize
        self._ran = False

    @property
    def clock(self) -> tuple[Timer, Callable[[], None]] | None:
        return self._timer, self._synchronize

    @property
    def device_timed(self) -> bool:
        """Always False: a timer's device window reads only the work its own profiler captured, which is krn's launches
        and not another language's, so these callees report the host clock."""
        return False

    @property
    def flush_bytes(self) -> int | None:
        return self._timer.flush_bytes

    @property
    def flush_kind(self) -> Flush:
        return self._timer.flush_kind

    def flush(self) -> None:
        self._timer.flush()

    def batch(self, calls: int) -> int:
        function = self._fn
        self._synchronize()
        began = time.perf_counter_ns()
        for _ in range(calls):
            function()
        self._synchronize()
        took = time.perf_counter_ns() - began
        self._ran = True
        return took

    def call(self, *, device: bool) -> Timing:
        self._synchronize()
        began = time.perf_counter_ns()
        device_ns = None
        if device:
            device_ns = self._timer.device_ns(self._run)
        else:
            self._run()
        self._synchronize()
        return Timing(host_ns=time.perf_counter_ns() - began, device_ns=device_ns)

    def outputs(self) -> None:
        if not self._ran:
            raise RuntimeError("the callable has not run")

    def close(self) -> None:
        """Nothing to release: the timer and the guard belong to the host and outlive the callee."""

    def _run(self) -> None:
        self._fn()
        self._ran = True


class Rotation[Out](Callee[Out]):
    """The callees of one version's input sets, taken in turn: each warm call, batch and isolated call runs on the set
    after the one before it, so a set's call comes back only after every other set's. The turn is taken between calls,
    never inside a timed one, and the sets share the host's timer, so the flush and the clock are the first set's. The
    protocol cools, observes and meters through the rotation's own guard."""

    def __init__(self, callees: Sequence[Callee[Out]], guard: Guard | None = None) -> None:
        super().__init__(guard)
        self.callees = tuple(callees)
        self._turn = 0
        self.batch_turns = 0

    @property
    def clock(self) -> tuple[Timer, Callable[[], None]] | None:
        return self.callees[0].clock

    @property
    def device_timed(self) -> bool:
        return self.callees[0].device_timed

    @property
    def flush_bytes(self) -> int | None:
        return self.callees[0].flush_bytes

    @property
    def flush_kind(self) -> Flush:
        return self.callees[0].flush_kind

    def flush(self) -> None:
        self.callees[self._turn].flush()

    def batch(self, calls: int) -> int | None:
        self.batch_turns += 1
        return self._next().batch(calls)

    def call(self, *, device: bool) -> Timing:
        return self._next().call(device=device)

    def outputs(self) -> Out:
        """What the set that ran last produced."""
        return self.callees[self._turn - 1].outputs()

    def close(self) -> None:
        for callee in self.callees:
            callee.close()

    def _next(self) -> Callee[Out]:
        callee = self.callees[self._turn]
        self._turn = (self._turn + 1) % len(self.callees)
        return callee
