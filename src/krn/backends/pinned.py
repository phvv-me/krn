import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from ..compiler.ir import ParamType, TensorType, slots
from ..constants import SPECIALIZATIONS

if TYPE_CHECKING:
    from ..runtime.api import HostArgument


@value
class DirectBuffers:
    """Map tensor arguments to buffer slots after counting pointers inside frozen structs."""

    fixed: tuple[tuple[int, Callable[[], HostArgument | None]], ...]
    places: tuple[int, ...]
    indexes: tuple[int, ...]

    @classmethod
    def plan(
        cls, abi: Sequence[tuple[str, ParamType]], arguments: Sequence[HostArgument], count: int
    ) -> DirectBuffers | None:
        """None unless the `count` buffers are those of the tensors and frozen structs among `arguments`, in order."""
        from ..frontend.kernel import holds_device_values

        fixed, places, indexes, index = [], [], [], 0
        for i, (name, kind) in enumerate(abi):
            if isinstance(kind, TensorType):
                places.append(i)
                indexes.append(index)
                index += 1
            elif pointers := sum(slot.role == "ptr" for slot in slots(name, kind)):
                if not holds_device_values(argument := arguments[i]):
                    return None
                fixed.append((i, weakref.ref(argument)))
                index += pointers
        return cls(fixed=tuple(fixed), places=tuple(places), indexes=tuple(indexes)) if index == count else None

    def accepts(self, arguments: Sequence[HostArgument]) -> bool:
        """Never reuse a packed record after a descriptor changes or expires."""
        return all((stored := ref()) is not None and arguments[index] is stored for index, ref in self.fixed)


class Pinned(ABC):
    """A prepared launch held to one call's tensors on one stream, queued by the fewest driver calls."""

    __slots__ = ()

    @abstractmethod
    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        """Queue a launch and keep its arguments alive until completion."""

    @abstractmethod
    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Hold the launch to `arguments`, tensors of the views it was pinned for that `takes` accepted."""

    @abstractmethod
    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Whether the launch can be held to `arguments`, tensors of the views it was pinned for."""

    @property
    def addressed(self) -> bool:
        """Allow a view to be replaced by its base at the same byte address."""
        return False

    @property
    def bare(self) -> Callable[[], None] | None:
        """Expose a single driver call for timing when available."""
        return None

    def rebind(self, arguments: Sequence[HostArgument]) -> bool:
        """Validate and bind under the launch lock, leaving the current binding intact on refusal."""
        if not self.takes(arguments):
            return False
        self.hold(arguments)
        return True


@lru_cache(maxsize=SPECIALIZATIONS)
def pointers(abi: tuple[tuple[str, ParamType], ...]) -> tuple[tuple[int, int], ...]:
    """Map tensor parameters to flattened pointer slots for rebinding."""
    found, offset = [], 0
    for place, (name, kind) in enumerate(abi):
        if isinstance(kind, TensorType):
            found.append((place, offset))
        offset += len(slots(name, kind))
    return tuple(found)
