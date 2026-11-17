"""A launch a backend encoded once, which a later launch of the same arguments submits again."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..runtime.api import Event, HostArgument, Stream


class Staged(ABC):
    """The encoded launch of one compiled kernel on one set of arguments: the pipeline or function, the argument
    record and the grid, with nothing left to read from the arguments. It holds none of them, so whoever submits it
    passes them again and they are kept until the launch completes."""

    @abstractmethod
    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        """Queue the launch on `stream` with no event of its own, for a call that returns nothing.

        The next marker of the stream covers it, and an event a launch costs a driver call. `arguments` are the values
        the launch was encoded from, in the kernel's parameter order."""

    @abstractmethod
    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        """Queue the launch on `stream` as `start` does, and return the event that resolves once it has run."""
