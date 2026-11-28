from collections.abc import Mapping
from enum import StrEnum, auto
from types import MappingProxyType

from .._internals.dataclass import value
from ..frontend.memory import Space


class Scope(StrEnum):
    """The threads that see a write made in a space, once the synchronization of that scope has run."""

    THREAD = auto()
    BLOCK = auto()
    CLUSTER = auto()
    DEVICE = auto()


class Aliasing(StrEnum):
    """Whether two references into one space can name the same bytes."""

    DISTINCT = auto()
    MAY_ALIAS = auto()


@value
class SpaceFacts:
    scope: Scope
    aliasing: Aliasing
    alignment: int | None
    async_completion_fences: bool


SPACE_FACTS: Mapping[Space, SpaceFacts] = MappingProxyType(
    {
        Space.GLOBAL: SpaceFacts(
            scope=Scope.DEVICE, aliasing=Aliasing.MAY_ALIAS, alignment=16, async_completion_fences=False
        ),
        Space.REGISTERS: SpaceFacts(
            scope=Scope.THREAD, aliasing=Aliasing.DISTINCT, alignment=None, async_completion_fences=False
        ),
        Space.LOCAL: SpaceFacts(
            scope=Scope.THREAD, aliasing=Aliasing.DISTINCT, alignment=None, async_completion_fences=False
        ),
        Space.SHARED: SpaceFacts(
            scope=Scope.BLOCK, aliasing=Aliasing.DISTINCT, alignment=16, async_completion_fences=False
        ),
        Space.CLUSTER_SHARED: SpaceFacts(
            scope=Scope.CLUSTER, aliasing=Aliasing.DISTINCT, alignment=16, async_completion_fences=False
        ),
        Space.TENSOR_MEMORY: SpaceFacts(
            scope=Scope.BLOCK, aliasing=Aliasing.DISTINCT, alignment=16, async_completion_fences=False
        ),
    }
)
