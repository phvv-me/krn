from collections.abc import Sequence
from typing import TYPE_CHECKING

from .pinned import Pinned

if TYPE_CHECKING:
    from ..runtime.api import HostArgument


class Addressed(Pinned):
    """A prepared launch that reads its operands' addresses itself at each call, as a vendor library's call does."""

    __slots__ = ()

    @property
    def addressed(self) -> bool:
        """True: a call reads each operand's buffer address and where its view starts (`located`)."""
        return True

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Nothing: a call reads its operands' addresses itself."""

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Always: a call reads dense memory of its shape and element type at any address."""
        return True
