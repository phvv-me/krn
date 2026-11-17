"""What each storage space promises a kernel: who sees a write, the alignment a vector access may assume, whether two
references can name the same bytes, and whether a completed asynchronous copy orders other memory.

A completed asynchronous copy orders only the bytes it wrote for its consumers. It is not a general memory fence, so
no space sets `async_completion_fences`; a barrier or an explicit fence orders the rest. Alignments marked here as
proposed follow the vendor memory models (PTX, HIP, Metal and the CUDA pipelines) and stay proposed until a receipt on
owned hardware confirms them. A lowering reads these facts before it emits an access, and refuses a space its target
does not admit.
"""

from collections.abc import Mapping
from enum import StrEnum, auto
from types import MappingProxyType

from krn._internals.dataclass import value
from krn.frontend.memory import Space


class Scope(StrEnum):
    """The threads that see a write made in a space, once the synchronization of that scope has run."""

    THREAD = auto()
    BLOCK = auto()
    CLUSTER = auto()
    DEVICE = auto()


class Aliasing(StrEnum):
    """Whether two references into one space can name the same bytes."""

    DISTINCT = auto()  # each allocation is its own: a tile, a thread's variable, or a declared shared array
    MAY_ALIAS = auto()  # two launch tensors can be views of one buffer, and the IR has no restrict qualifier


@value
class SpaceFacts:
    scope: Scope
    aliasing: Aliasing
    alignment: int | None  # bytes a vector access may assume; None means the natural alignment of the element
    async_completion_fences: bool  # whether a completed asynchronous copy orders writes it did not make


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
