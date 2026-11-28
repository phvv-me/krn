"""krn's Metal timer: kbench's, waiting on krn's own queue, with the busy time of the kernels krn submitted."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from kbench.timers import MetalTimer as HostMetalTimer

from ...errors import TargetError
from ...hw.enums import DeviceKind, Vendor
from ..enums import Activity
from .timers import Timer, window_busy_ns

try:
    import Metal
except ImportError:  # no PyObjC Metal on this host: the Metal timer is never selected
    Metal = None

if TYPE_CHECKING:
    from ...runtime.api import Device


class MetalTimer(Timer, HostMetalTimer):
    """kbench's Metal timer, waiting on krn's own queue, as torch's versions wait on torch's: Metal orders work within
    one queue only. Device time is the busy time of the kernels whose command buffers the profiler observed. Apple
    Silicon has one GPU, the system default device."""

    activities = Activity.KERNEL

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.adapter.vendor is Vendor.APPLE and device.kind is DeviceKind.GPU

    @property
    def device_timed(self) -> bool:
        return True

    def __init__(self, device: Device) -> None:
        if Metal is None:
            raise TargetError(
                "Metal timer", device.adapter.name, "PyObjC Metal is not installed", 'install "krn[apple]"'
            )
        HostMetalTimer.__init__(self)
        self._device = device

    def device_ns(self, work: Callable[[], None]) -> int | None:
        return window_busy_ns(work, activities=self.activities, device_index=0)

    def synchronize(self) -> None:
        self._device.sync()
