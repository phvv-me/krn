from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core.stream import CoreStream


class NativeBuffer(ABC):
    """One device allocation, alive for as long as the object is."""

    @abstractmethod
    def free(self, stream: CoreStream) -> None:
        """Give the memory back, ordered on `stream` after the work queued on it."""

    @property
    @abstractmethod
    def handle(self) -> int:
        """The device address of the allocation."""
