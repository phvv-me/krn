import warnings
from collections.abc import Callable
from functools import cached_property
from typing import TYPE_CHECKING

from kbench.timers import CUDATimer as HostCUDATimer

from ...errors import TargetError
from ...hw.enums import DeviceKind, Vendor
from ..enums import Activity
from ..exceptions import FeatureUnavailable, MissingPermission, PermissionRefusal
from .timers import Timer, ordinal, window_busy_ns

try:
    from cuda.core import Device as CoreDevice
except ImportError:
    CoreDevice = None

if TYPE_CHECKING:
    from ...runtime.api import Device


class CUDATimer(Timer, HostCUDATimer):
    """kbench's CUDA timer on the device's ordinal. Device time is the busy time of the kernels and copies in a CUPTI
    window, read in its own loop, since tracing perturbs host time."""

    activities = Activity.DEFAULT

    @cached_property
    def device_timed(self) -> bool:
        """Whether CUPTI grants the activity window, probed when a profile first asks."""
        try:
            window_busy_ns(lambda: None, activities=self.activities, device=self._device)
        except TargetError as refused:
            kind = MissingPermission if isinstance(refused, PermissionRefusal) else FeatureUnavailable
            warnings.warn(kind(refused.feature, refused.reason, refused.instead), stacklevel=2)
            return False
        return True

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.adapter.vendor is Vendor.NV and device.kind is DeviceKind.GPU

    def __init__(self, device: Device) -> None:
        if CoreDevice is None:
            raise TargetError("CUDA timer", device.adapter.name, "cuda-core is not installed", 'install "krn[nvidia]"')
        HostCUDATimer.__init__(self, ordinal(device))
        self._device = device

    def device_ns(self, work: Callable[[], None]) -> int | None:
        return window_busy_ns(work, activities=self.activities, device=self._device)
