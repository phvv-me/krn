"""An encoded launch that later calls of other tensors of the same views queue again, encoding nothing anew."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..exceptions.program import ProgramErrors
    from ..runtime.api import HostArgument, Stream

# a launch held to one call's arguments on one stream: each call queues it again for those very objects
type Pinned = Callable[[tuple[HostArgument, ...]], None]


class Prepared(ABC):
    """An encoded launch that owns its argument record, so each start writes the call's tensor addresses into it.

    No other holder of the launch it was prepared from sees the writes. `fails` says whether the kernel can fail, so
    that a start reads the origin of the call a failure names."""

    @abstractmethod
    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        """Queue the launch on `stream` for `arguments`, whose tensors have the views it was encoded for.

        `arguments` are in the kernel's parameter order, as `Staged.start` takes them."""

    def __init__(self, errors: ProgramErrors | None) -> None:
        self.fails = errors is not None

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> Pinned | None:
        """The launch held to these very `arguments` on `stream`, or None where the backend keeps none.

        A call that repeats them queues it with nothing written or checked again (`launcher.Hot`)."""
        return None
