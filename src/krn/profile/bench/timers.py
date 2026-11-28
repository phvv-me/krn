"""The device clock behind each measurement. The flush and the synchronization are kbench's timers, the one code every
language on a machine is flushed by; krn's timers subclass them (`cpu_timer`, `cuda_timer`, `metal_timer`), adding only
krn's device window. This module holds the root they share and the window's reading."""

from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

from kbench.timers import Timer as HostTimer

from ...errors import TargetError
from ..enums import Activity
from ..profiler import Profiler
from ..trace import busy_ns

if TYPE_CHECKING:
    from ...runtime.api import Device


def ordinal(device: Device) -> int:
    """The CUDA-visible ordinal the driver and CUPTI address the device by."""
    if device.ordinal is None:
        raise TargetError(
            "device ordinal",
            device.adapter.name,
            "the driver lists no ordinal for this device",
            "profile a listed device",
        )
    return device.ordinal


def window_busy_ns(work: Callable[[], None], *, activities: Activity, device_index: int) -> int:
    """The busy time of the kernels and copies one run of `work` issued, in a native activity window."""
    _, profile = Profiler.capture(work, activities=activities, device_index=device_index)
    return busy_ns((record.start_ns, record.end_ns) for record in (*profile.kernels, *profile.memcpys))


class Timer(HostTimer):
    """The clock of one krn device, kbench's timer of its kind, so its flush is the one every language gets.

    `activities` names the kinds its device window collects."""

    activities: ClassVar[Activity] = Activity(0)

    @abstractmethod
    def __init__(self, device: Device) -> None:
        """Build the timer of `device` on its kbench base."""

    @classmethod
    @abstractmethod
    def accepts(cls, device: Device) -> bool:
        """Whether this timer times `device`."""

    @property
    def device_timed(self) -> bool:
        """Whether a device window times a call on this device; a timer with no window reports host time only."""
        return False
