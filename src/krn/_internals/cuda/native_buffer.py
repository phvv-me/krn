"""The device memory of one allocation, which `CUDATensor` addresses and the device library frees."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .native_stream import NativeStream


class NativeBuffer(ABC):
    """One device allocation, alive for as long as the object is."""

    @abstractmethod
    def free(self, stream: NativeStream) -> None:
        """Give the memory back, ordered on `stream` after the work queued on it."""

    @property
    @abstractmethod
    def handle(self) -> int:
        """The device address of the allocation."""
