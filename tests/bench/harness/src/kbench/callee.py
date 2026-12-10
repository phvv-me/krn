"""What a protocol run times. `Synchronized` times a Python callable on the host clock, with the device's synchronize
around the call. `Pipe` drives a child process that speaks JSON lines, so a language with its own runtime is timed by
that runtime while Python keeps the stop rules. Both take the thermal guard of their device, so every language on one
device waits on the same rule. `Rotation` takes the callees of one version's input sets in turn."""

import json
import os
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from ._values import value
from .placement import RanOn
from .protocol import Conditions, Flush

QUIT_SECONDS = 30  # how long a child may take to quit before its process group is killed

if TYPE_CHECKING:
    from pathlib import Path

    from .timers import Timer

type JSON = dict[str, JSON] | list[JSON] | str | int | float | bool | None


@value
class Timing:
    """One synchronized call: the host time from issue to completion, and the device busy time where the callee
    timed the call on the device, else None."""

    host_ns: int
    device_ns: int | None = None


@value
class Metered:
    """What a device's counters read over one stretch of a protocol run: the energy the device used, the mean clock
    while it was on, and the share of the time it was powered off. A field is None where the counters give none."""

    joules: float | None
    clock_mhz: float | None
    off_share: float | None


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


class Pipe(Callee[JSON]):
    """A child process that answers JSON lines. It gets `init` once with its config and replies with `device_timed` and
    `flush`; then `flush`, `call` with `device`, `batch` with `calls`, and `outputs` per sample; then `quit`. A `batch`
    reply carries the host time of `calls` back-to-back calls, synchronized before the first and after the last. The
    child times its own calls, and each `call` reply carries `host_ns` and `device_ns`, which Python reads and never
    times itself. A `call` reply
    may carry `ran_on`, the placement the child read from its runtime; without it, the call ran on `default`."""

    def __init__(
        self,
        command: Sequence[str],
        config: dict[str, JSON],
        guard: Guard | None = None,
        *,
        default: RanOn = RanOn.UNKNOWN,
        cwd: Path | None = None,
    ) -> None:
        super().__init__(guard)
        child = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=cwd, start_new_session=True
        )
        if child.stdin is None or child.stdout is None:
            raise RuntimeError(f"the child {command[0]} was started without its pipes")
        self._child, self._to_child, self._from_child = child, child.stdin, child.stdout
        reply = self._ask({"cmd": "init", "config": config})
        self._device_timed = _flag(reply, "device_timed")
        self._flush_kind = Flush(_text(reply, "flush"))
        self._default, self._ran_on = default, default

    @property
    def device_timed(self) -> bool:
        return self._device_timed

    @property
    def flush_bytes(self) -> int | None:
        return None

    @property
    def flush_kind(self) -> Flush:
        return self._flush_kind

    @property
    def ran_on(self) -> RanOn:
        """Where the last call ran, as the child reported it, or the default where it reported nothing."""
        return self._ran_on

    def flush(self) -> None:
        self._ask({"cmd": "flush"})

    def batch(self, calls: int) -> int:
        return _integer(self._ask({"cmd": "batch", "calls": calls}), "host_ns")

    def call(self, *, device: bool) -> Timing:
        reply = self._ask({"cmd": "call", "device": device})
        device_ns = None if reply["device_ns"] is None else _integer(reply, "device_ns")
        self._ran_on = RanOn(_text(reply, "ran_on")) if "ran_on" in reply else self._default
        return Timing(host_ns=_integer(reply, "host_ns"), device_ns=device_ns)

    def outputs(self) -> JSON:
        return self._ask({"cmd": "outputs"})["outputs"]

    def close(self) -> None:
        """Ask the child to quit, and kill its process group when it has not within `QUIT_SECONDS`.

        A child inside a call that overran its bound reads `quit` only once that call ends, and the group holds what it
        started under `mb run`, which would keep the device busy past the item."""
        self._send({"cmd": "quit"})
        try:
            self._child.wait(timeout=QUIT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(self._child.pid, signal.SIGKILL)
            self._child.wait()

    def _send(self, message: dict[str, JSON]) -> None:
        self._to_child.write(json.dumps(message) + "\n")
        self._to_child.flush()

    def _ask(self, message: dict[str, JSON]) -> dict[str, JSON]:
        self._send(message)
        line = self._from_child.readline()
        if not line:
            raise RuntimeError(f"the child {self._child.args!r} closed its output after {message['cmd']!r}")
        reply = json.loads(line)
        if not isinstance(reply, dict):
            raise RuntimeError(f"the child replied {line.strip()!r}, not an object")
        if "error" in reply:
            raise RuntimeError(f"the child failed {message['cmd']!r}: {reply['error']}")
        return reply


def _flag(reply: dict[str, JSON], key: str) -> bool:
    value = reply[key]
    if not isinstance(value, bool):
        raise RuntimeError(f"the child replied {key}={value!r}, not a flag")
    return value


def _text(reply: dict[str, JSON], key: str) -> str:
    value = reply[key]
    if not isinstance(value, str):
        raise RuntimeError(f"the child replied {key}={value!r}, not text")
    return value


def _integer(reply: dict[str, JSON], key: str) -> int:
    value = reply[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise RuntimeError(f"the child replied {key}={value!r}, not an integer")
    return value
