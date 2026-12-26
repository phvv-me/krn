from cuda.bindings import driver as cu
from cuda.core import Event

from ..status import check


class CoreEvent:
    """A point in one stream's order; the device clock reads it when the event records timing."""

    def __init__(self, core: Event) -> None:
        self.core = core

    def done(self) -> bool:
        """Whether the device has passed the point, without blocking the host."""
        return self.core.is_done

    def elapsed_since(self, earlier: CoreEvent) -> float:
        """Milliseconds from `earlier` to this event, on the device clock."""
        if not isinstance(earlier, CoreEvent):
            raise TypeError(f"a CUDA event is timed against a CUDA event, not {type(earlier).__name__}")
        return self.core - earlier.core

    def sync(self) -> None:
        """Block the host until the device passes the point."""
        check(cu.cuEventSynchronize(self.core.handle)[0], "cuEventSynchronize")
