"""The instantiated graph a device library replays, which `CUDAGraph` holds."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .native_stream import NativeStream


class NativeGraph(ABC):
    """A captured graph, instantiated and ready to replay on any stream."""

    @abstractmethod
    def launch(self, stream: NativeStream) -> None:
        """Queue one replay of the graph on `stream`, without waiting for it."""
