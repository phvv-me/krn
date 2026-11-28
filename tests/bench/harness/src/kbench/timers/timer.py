"""The clock every host's timer is: a flush, a synchronize, and the device time where the timer has one."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

from ..protocol import Flush


class Timer(ABC):
    """The clock of one host. `flush` evicts the caches the next sample would find warm, and `flush_kind` says what it
    did. `synchronize` returns once the queued work has completed. `device_ns` is the device time of one run of `work`,
    and None where the timer has no device time. A timer that reports device time times `work` itself."""

    flush_kind: ClassVar[Flush]
    _nbytes: int

    @abstractmethod
    def flush(self) -> None:
        """Evict the caches that the next sample would otherwise find warm."""

    @abstractmethod
    def synchronize(self) -> None:
        """Return once every operation queued on the device has completed."""

    @property
    def flush_bytes(self) -> int:
        """The bytes the flush reads, sets or fills, which each timer sets as it builds its flush."""
        return self._nbytes

    def device_ns(self, work: Callable[[], None]) -> int | None:
        """The device time of one run of `work`, None with no device time."""
        return None
