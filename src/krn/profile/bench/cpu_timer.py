"""krn's CPU timer: kbench's, since a CPU call returns when it has finished and has no device window."""

from typing import TYPE_CHECKING

from kbench.timers import CPUTimer as HostCPUTimer

from ...hw.enums import DeviceKind
from .timers import Timer

if TYPE_CHECKING:
    from ...runtime.api import Device


class CPUTimer(Timer, HostCPUTimer):
    """kbench's CPU timer: the host clock is the clock of the work."""

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.kind is DeviceKind.CPU

    def __init__(self, device: Device) -> None:
        HostCPUTimer.__init__(self)
