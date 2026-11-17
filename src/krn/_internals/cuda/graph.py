"""A graph recorded from one stream's work and replayed on any stream, holding what its nodes read for its lifetime."""

from collections.abc import Callable
from contextlib import suppress

from krn._internals.driver.errors import CUDAError
from krn.runtime.completion import Held
from krn.runtime.retained import Retained

from .native_graph import NativeGraph
from .native_stream import NativeStream


class CUDAGraph(Retained):
    """A captured graph. It keeps the holds its nodes read for as long as the graph lives. The stream that queues a
    replay keeps the graph itself until the device passes the replay."""

    def __init__(self, native: NativeGraph, kept: tuple[Held, ...]) -> None:
        self.native = native
        self.kept = kept

    @classmethod
    def capture(
        cls, native: NativeStream, body: Callable[[], None], take_kept: Callable[[], tuple[Held, ...]]
    ) -> CUDAGraph:
        """Record the work `body` queues on `native` into a graph, keeping the holds `take_kept` hands over once the
        capture ends. Nothing runs while it is recorded. A body that raises leaves no graph, and its exception
        propagates, even when the driver has invalidated the capture and refuses to end it."""
        native.begin_capture()
        try:
            body()
        except BaseException:
            take_kept()
            with suppress(CUDAError):
                native.end_capture()
            raise
        return cls(native.end_capture(), take_kept())

    def launch(self, native: NativeStream) -> None:
        """Queue one replay on `native`, without waiting for it."""
        self.native.launch(native)
