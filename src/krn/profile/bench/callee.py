"""What krn's protocol run times on its own device. `InProcess` times a Python callable on its device's clock, under
the guard its host gives every language. The protocol and the callees that need no device live in kbench, so every
language shares them."""

import time
from collections import deque
from collections.abc import Callable

from kbench.callee import Callee, Guard, Timing
from kbench.protocol import Flush

from .timers import Timer


class InProcess[Out](Callee[Out]):
    """A Python callable timed on its device: host time from the device timer's synchronized clock, and device time
    from a profiled window around the same call."""

    def __init__(self, fn: Callable[[], Out], timer: Timer, guard: Guard | None = None) -> None:
        super().__init__(guard)
        self._fn = fn
        self._timer = timer
        self._last: deque[Out] = deque(maxlen=1)

    @property
    def clock(self) -> tuple[Timer, Callable[[], None]] | None:
        return self._timer, self._timer.synchronize

    @property
    def device_timed(self) -> bool:
        return self._timer.device_timed

    @property
    def flush_bytes(self) -> int | None:
        return self._timer.flush_bytes

    @property
    def flush_kind(self) -> Flush:
        return self._timer.flush_kind

    def flush(self) -> None:
        self._timer.flush()

    def batch(self, calls: int) -> int:
        fn, timer = self._fn, self._timer
        timer.synchronize()
        began = time.perf_counter_ns()
        for _ in range(calls - 1):
            fn()
        self._run()  # the last call's outputs are the ones a check reads
        timer.synchronize()
        return time.perf_counter_ns() - began

    def call(self, *, device: bool) -> Timing:
        self._timer.synchronize()
        began = time.perf_counter_ns()
        device_ns = None
        if device:
            device_ns = self._timer.device_ns(self._run)
        else:
            self._run()
        self._timer.synchronize()
        return Timing(host_ns=time.perf_counter_ns() - began, device_ns=device_ns)

    def outputs(self) -> Out:
        if not self._last:
            raise RuntimeError("the callable has not run")
        return self._last[0]

    def close(self) -> None:
        """Nothing to release: the timer and the guard belong to the device and outlive the callee."""

    def _run(self) -> None:
        self._last.append(self._fn())
