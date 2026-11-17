"""The device memory of one allocation, which `CUDATensor` addresses and the device library frees."""

from abc import ABC, abstractmethod


class NativeBuffer(ABC):
    """One device allocation, alive for as long as the object is."""

    @property
    @abstractmethod
    def handle(self) -> int:
        """The device address of the allocation."""
