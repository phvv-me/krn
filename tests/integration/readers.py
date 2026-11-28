from collections.abc import Callable

from kbench.protocol import Flush

from krn.profile.bench.callee import InProcess
from krn.profile.bench.host import timer_of
from krn.runtime.host import Device


class Steady[Out](InProcess[Out]):
    """A callable on its device with nothing flushed, read or waited for between 2 samples."""

    @property
    def flush_kind(self) -> Flush:
        return Flush.NONE

    def __init__(self, fn: Callable[[], Out], device: Device) -> None:
        super().__init__(fn, timer_of(device))

    def cool(self) -> None:
        """Nothing: a series of launches this short does not heat the device."""

    def flush(self) -> None:
        """Nothing: the elements stay where the call before left them."""

    def observe(self) -> None:
        """Nothing: a sensor read takes far longer than the launch it would follow."""
