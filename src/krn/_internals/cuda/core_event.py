"""The `cuda.core` event behind `NativeEvent`."""

from cuda.bindings import driver as cu
from cuda.core import Event

from .native_event import NativeEvent
from .status import check


class CoreEvent(NativeEvent):
    """A `cuda.core` event; the device clock reads it when the event records timing."""

    def __init__(self, core: Event) -> None:
        self.core = core

    def done(self) -> bool:
        return self.core.is_done

    def elapsed_since(self, earlier: NativeEvent) -> float:
        if not isinstance(earlier, CoreEvent):
            raise TypeError(f"a CUDA event is timed against a CUDA event, not {type(earlier).__name__}")
        return self.core - earlier.core

    def sync(self) -> None:
        # the driver call, not `cuda.core`'s sync: its failure is the driver's CUDAError, which quarantines the stream
        check(cu.cuEventSynchronize(self.core.handle)[0], "cuEventSynchronize")
