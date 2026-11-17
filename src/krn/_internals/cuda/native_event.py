"""The event a device library records in a stream, which `CUDAEvent` resolves through."""

from abc import ABC, abstractmethod


class NativeEvent(ABC):
    """A point in one stream's order, as the device library records it."""

    @abstractmethod
    def done(self) -> bool:
        """Whether the device has passed the point, without blocking the host."""

    @abstractmethod
    def elapsed_since(self, earlier: NativeEvent) -> float:
        """Milliseconds from `earlier` to this event, on the device clock."""

    @abstractmethod
    def sync(self) -> None:
        """Block the host until the device passes the point."""
