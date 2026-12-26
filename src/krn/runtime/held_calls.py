"""The recording of a held library call (`krn.ops.held`): the device work one call does, told by the runtime as it
happens. The runtime calls these hooks; each is one context variable read when no call records."""

from abc import ABC, abstractmethod
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..frontend.memory import Tensor
    from ..types.numbers.floating import Selector
    from ..types.numbers.scalar import Scalar
    from .api import HostArgument
    from .launcher import HeldLaunch


class Recorder(ABC):
    """What one call of a held function does on its devices, as the runtime tells it."""

    @abstractmethod
    def allocated(self, tensor: Tensor, dtype: type[Scalar] | Selector, shape: tuple[int, ...]) -> None:
        """A device made `tensor` for `_empty(dtype, *shape)`."""

    @abstractmethod
    def launched(self, hot: HeldLaunch, operands: tuple[HostArgument, ...]) -> None:
        """A held launch queued `operands`: a kernel's (`Hot.take`) or a vendor library's (`HeldLaunch.__call__`)."""

    @abstractmethod
    def spoil(self) -> None:
        """The call did what a replay of its allocations and held launches would not.

        It copied, read on the host, ran a vendor library, waited for another stream or replayed a graph.
        """


active: ContextVar[Recorder | None] = ContextVar("krn_held_recording", default=None)


def allocated(tensor: Tensor, dtype: type[Scalar] | Selector, shape: tuple[int, ...]) -> None:
    if (recording := active.get()) is not None:
        recording.allocated(tensor, dtype, shape)


def spoil() -> None:
    if (recording := active.get()) is not None:
        recording.spoil()
