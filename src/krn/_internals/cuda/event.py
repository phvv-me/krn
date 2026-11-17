"""The event a CUDA stream records, resolved by the device's waiter once the device passes it."""

from collections.abc import Callable

from krn._internals.driver import CUDAError
from krn.runtime.api import Event
from krn.runtime.completion import Completion, Keeper, Waiter

from .native_event import NativeEvent


class CUDAEvent(Completion):
    """A point in a stream's order. A fault the device reports quarantines the stream's keeper, so no later launch runs
    on arguments the device may still be reading."""

    def __init__(self, native: NativeEvent, waiter: Waiter, keeper: Keeper) -> None:
        super().__init__()
        self.native, self._waiter, self._keeper = native, waiter, keeper

    def done(self) -> bool:
        return self.native.done()

    def elapsed_since(self, earlier: Event) -> float:
        if not isinstance(earlier, CUDAEvent):
            raise TypeError(f"CUDA events are timed against CUDA events, not {type(earlier).__name__}")
        if not (self.done() and earlier.done()):
            raise RuntimeError("elapsed_since needs two events that have completed")
        return self.native.elapsed_since(earlier.native)

    def subscribe(self, callback: Callable[[], None]) -> bool:
        resolved = super().subscribe(callback)
        if not resolved:
            self._waiter.watch(self)
        return resolved

    def _finish(self) -> None:
        try:
            self.native.sync()
        except CUDAError as fault:
            self._keeper.quarantine(fault)
            raise
