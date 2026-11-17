"""What krn's protocol run times on its own device. `InProcess` times a Python callable on its device's clock, under
the device's thermal guard. The protocol and the callees that need no device live in kbench, so every language shares
them."""

import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from kbench.callee import Callee, Timing
from kbench.protocol import Flush

from .thermal import ThermalGuard
from .timers import Timer

if TYPE_CHECKING:
    from krn.runtime.api import Device


class InProcess[Out](Callee[Out]):
    """A Python callable timed on its device: host time from the device timer's synchronized clock, and device time
    from a profiled window around the same call."""

    def __init__(self, fn: Callable[[], Out], device: Device) -> None:
        super().__init__(ThermalGuard.for_device(device))
        self._fn = fn
        self._timer = Timer.for_device(device)
        self._last: deque[Out] = deque(maxlen=1)

    @property
    def device_timed(self) -> bool:
        return self._timer.device_timed

    @property
    def flush_kind(self) -> Flush:
        return self._timer.flush_kind

    def flush(self) -> None:
        self._timer.flush()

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
