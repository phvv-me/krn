from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from .._internals.budget import SPECIALIZATIONS
from ..compiler.ir import ParamType, TensorType, slots

if TYPE_CHECKING:
    from ..runtime.api import HostArgument


class Pinned(ABC):
    """A prepared launch held to one call's tensors on one stream, queued by the fewest driver calls."""

    __slots__ = ()

    @property
    def addressed(self) -> bool:
        """Whether a call reads of each operand only its storage and where its view starts there, so a held call may
        pass, for a view it made for launches alone, the tensor whose storage that view reads from the same byte
        (`krn.lib.held`)."""
        return False

    @property
    def bare(self) -> Callable[[], None] | None:
        """The driver call alone that queues the launch on the arguments it holds, without the stream's records of
        it: the floor `krn.profile.ladder` times a launch against. None where no one call queues it."""
        return None

    @abstractmethod
    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        """Queue the launch on `arguments`, the tensors it is held to, which the stream keeps until it completes."""

    @abstractmethod
    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Hold the launch to `arguments`, tensors of the views it was pinned for that `takes` accepted."""

    @abstractmethod
    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Whether the launch can be held to `arguments`, tensors of the views it was pinned for."""


@lru_cache(maxsize=SPECIALIZATIONS)
def pointers(abi: tuple[tuple[str, ParamType], ...]) -> tuple[tuple[int, int], ...]:
    """Each tensor parameter's place among the parameters, and its pointer's among the launch's flat fields (`slots`),
    which `Pinned.hold` rewrites for other tensors of the same views."""
    found, at = [], 0
    for place, (name, kind) in enumerate(abi):
        if isinstance(kind, TensorType):
            found.append((place, at))
        at += len(slots(name, kind))
    return tuple(found)
