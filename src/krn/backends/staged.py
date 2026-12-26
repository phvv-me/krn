from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..runtime.api import Event, HostArgument, Stream
    from .prepared import Prepared


class Staged(ABC):
    """The encoded launch of one compiled kernel on one set of arguments: the pipeline or function, the argument record
    and the grid, with nothing left to read from the arguments."""

    @abstractmethod
    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        """Queue the launch on `stream` with no event of its own, for a call that returns nothing."""

    @abstractmethod
    def prepare(self) -> Prepared | None:
        """This launch as a `Prepared` one, or None when a call of other tensors must be encoded anew."""

    @abstractmethod
    def rebound(self, arguments: Sequence[HostArgument]) -> Staged:
        """The same launch encoded for other arguments of the same dtypes, shapes, strides and devices."""

    def released(self) -> Staged:
        """This launch holding none of its arguments' storage.

        A cache keeps it past them and encodes it again for later arguments (`rebound`). A launch that names its
        arguments by address holds none."""
        return self

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        """Queue the launch on `stream` as `start` does, and return the event that resolves once it has run."""
        self.start(stream, arguments)
        return stream.record()
