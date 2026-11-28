from enum import StrEnum, auto

from .._internals.dataclass import value
from ..errors import OwnershipError


class Provider(StrEnum):
    """Who allocated the bytes: the host arrays krn owns, a device's default pool, a graph's memory resource, or a
    DLPack producer whose deleter releases the bytes once krn lets go."""

    HOST = auto()
    POOL = auto()
    GRAPH = auto()
    IMPORTED = auto()


class Route(StrEnum):
    """How a tensor's bytes were reached: a view of a producer's memory, a copy of an object through the protocol it
    was read by, a host factory's fill, or memory the device allocated and never copied from the host."""

    ALLOCATED = auto()
    VIEW = auto()
    DLPACK = auto()
    ARRAY = auto()
    BUFFER = auto()
    SEQUENCE = auto()
    FACTORY = auto()
    COPY = auto()


@value
class Allocation:
    """The record each storage keeps: its provider, the pool that owns it (a device token, "host" for host memory, or
    the exporter's pool for an import), the exporter's type name for an import, and the route its bytes were reached by.
    A copy that normalized a strided or Fortran-ordered array is recorded as a copy of the array, with `normalized`."""

    provider: Provider
    pool: str
    producer: str = ""
    route: Route = Route.ALLOCATED
    normalized: bool = False

    def require_pool(self, pool: str, *, instead: str) -> None:
        """Raise OwnershipError unless krn may free this allocation into `pool`: never an import, which its producer's
        deleter releases, and never another pool than the one that allocated it."""
        if self.provider is Provider.IMPORTED:
            raise OwnershipError(
                f"krn cannot free the memory {self.producer} exported into pool {pool}: the exporter's deleter "
                "releases it when the last tensor over it is released",
                instead,
            )
        if self.pool != pool:
            raise OwnershipError(
                f"the memory was allocated from pool {self.pool} ({self.provider}), not pool {pool}", instead
            )
