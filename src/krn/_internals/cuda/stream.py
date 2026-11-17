"""An in-order device queue that holds what its work reads until the device passes a marker after the work."""

from typing import TYPE_CHECKING

from krn.runtime.completion import Keeper, Waiter
from krn.runtime.retained import Retained

from .event import CUDAEvent

if TYPE_CHECKING:
    from .native_graph import NativeGraph
    from .native_stream import NativeStream


class CUDAStream:
    """A stream of `native` work. `keep` holds objects until the work queued before the call completes, and a
    marker recorded after that work releases them once the device passes it. A capture keeps its arguments for the
    graph that replays them, since a graph's markers cannot be queried."""

    def __init__(self, native: NativeStream, waiter: Waiter) -> None:
        self.native = native
        self._waiter = waiter
        self._keeper = Keeper()
        self._captured: list[Retained] = []

    def __cuda_stream__(self) -> tuple[int, int]:
        """The CUDA stream protocol: its version and its CUstream handle."""
        return 0, self.native.handle

    @property
    def capturing(self) -> bool:
        return self.native.capturing

    def begin_capture(self) -> None:
        self.native.begin_capture()

    def end_capture(self) -> NativeGraph:
        return self.native.end_capture()

    def keep(self, *held: Retained) -> None:
        """Hold `held` until the work enqueued before this call completes. Call it right after enqueueing that work.
        A capture holds them for the graph instead, since no marker of a capture can be waited for."""
        if self.capturing:
            self._captured.extend(held)
            return
        self._keeper.keep("held objects", held)
        if self._keeper.full:
            self.record()

    def pending(self) -> tuple[str, ...]:
        """The names of the holds still waiting for the device to pass their marker, oldest first."""
        return self._keeper.pending()

    def record(self) -> CUDAEvent:
        """A marker after the work queued so far. It releases the holds before it once the device passes it."""
        event = CUDAEvent(self.native.record(), self._waiter, self._keeper)
        if not self.capturing:
            self._keeper.mark(event)
        return event

    def sync(self) -> None:
        """Block the host until the work queued so far completes, and raise what the device reported for it."""
        self.record().wait()

    def take_kept(self) -> tuple[Retained, ...]:
        """The objects a capture kept since it began or since the last take, for the graph that replays them."""
        kept, self._captured = tuple(self._captured), []
        return kept

    def wait(self, event: CUDAEvent) -> None:
        """Make the work queued later on this stream wait for `event`, without blocking the host."""
        self.native.wait(event.native)
