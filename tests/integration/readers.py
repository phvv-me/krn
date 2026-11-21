"""The callee of a launch that is timed back to back with the launch before it."""

from kbench.protocol import Flush

from krn.profile.bench.callee import InProcess


class Steady[Out](InProcess[Out]):
    """A callable on its device with nothing flushed, read or waited for between 2 samples.

    The harness that times the examples flushes the caches, waits for the device to cool and reads its sensors
    around each sample of a whole kernel. A flush leaves the elements of a short launch cold, which hid a math
    function behind the memory on a CPU, and the 2 sensor reads take 50 ms on an NVIDIA card, 1,000 times such a
    launch (2026-11-20). The conditions of the device are still read once, after the series."""

    @property
    def flush_kind(self) -> Flush:
        return Flush.NONE

    def cool(self) -> None:
        """Nothing: a series of launches this short does not heat the device."""

    def flush(self) -> None:
        """Nothing: the elements stay where the call before left them."""

    def observe(self) -> None:
        """Nothing: a sensor read takes far longer than the launch it would follow."""
