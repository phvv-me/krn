from collections.abc import Callable, Iterable
from functools import cache
from typing import TYPE_CHECKING

from kbench.protocol import Flush
from kbench.timers import CPUTimer, CUDATimer, MetalTimer, Timer

from krn.hw.enums import DeviceKind, Vendor
from krn.runtime.api import Device

try:
    from krn._internals.apple.runtime import AppleGPUDevice as AppleDevice
except ImportError:
    AppleDevice = None

if TYPE_CHECKING:
    from krn._internals.apple.runtime import AppleGPUDevice

NANOSECONDS = 1e9


class QueueTimer(Timer):
    """The host clock of an AMD or Intel GPU, whose caches nothing here flushes."""

    flush_kind = Flush.NONE

    def __init__(self, device: Device) -> None:
        self._device = device
        self._nbytes = 0

    def flush(self) -> None:
        """Leave the caches as they are, as `flush_kind` says."""

    def synchronize(self) -> None:
        self._device.sync()


class AppleTimer(MetalTimer):
    """kbench's Metal timer on krn's own queue, since Metal orders work within one queue only. Device time is the time
    in which at least one of a call's command buffers ran."""

    def __init__(self, device: AppleGPUDevice) -> None:
        super().__init__()
        self._device = device

    def device_ns(self, work: Callable[[], None]) -> int:
        self._device.sync()
        with self._device.commands.timing() as commands:
            work()
            self._device.sync()
        return round(NANOSECONDS * _covered((each.GPUStartTime(), each.GPUEndTime()) for each in commands))

    def synchronize(self) -> None:
        self._device.sync()


@cache
def timer_of(device: Device) -> Timer:
    """The timer of `device`: kbench's for its kind, so its flush is the one every language gets."""
    if device.kind is DeviceKind.CPU:
        return CPUTimer()
    if device.adapter.vendor is Vendor.NV:
        return CUDATimer(device.ordinal or 0)
    if AppleDevice is not None and isinstance(device, AppleDevice):
        return AppleTimer(device)
    return QueueTimer(device)


def _covered(intervals: Iterable[tuple[float, float]]) -> float:
    """The length of the union of `intervals`."""
    total = reached = 0.0
    for start, end in sorted(intervals):
        total += max(end - max(start, reached), 0.0)
        reached = max(reached, end)
    return total
