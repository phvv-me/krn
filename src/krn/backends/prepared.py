from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..exceptions.program import ProgramErrors
    from ..runtime.api import HostArgument, Stream

type Pinned = Callable[[tuple[HostArgument, ...]], None]


class Prepared(ABC):
    """An encoded launch that owns its argument record, so each start writes the call's tensor addresses into it."""

    @abstractmethod
    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        """Queue the launch on `stream` for `arguments`, whose tensors have the views it was encoded for."""

    def __init__(self, errors: ProgramErrors | None) -> None:
        self.fails = errors is not None

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> Pinned | None:
        """The launch held to these very `arguments` on `stream`, or None where the backend keeps none."""
        return None
