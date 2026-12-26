from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING

from ...runtime.completion import Held
from ...runtime.retained import Retained
from ..driver.errors import CUDAError

if TYPE_CHECKING:
    from .core.graph import CoreGraph
    from .core.stream import CoreStream


class CUDAGraph(Retained):
    """A captured graph. It keeps the holds its nodes read for as long as the graph lives. The stream that queues a
    replay keeps the graph itself until the device passes the replay."""

    def __init__(self, native: CoreGraph, kept: tuple[Held, ...]) -> None:
        self.native = native
        self.kept = kept

    @classmethod
    def capture(
        cls, native: CoreStream, body: Callable[[], None], take_kept: Callable[[], tuple[Held, ...]]
    ) -> CUDAGraph:
        """Record the work `body` queues on `native` into a graph, keeping the holds `take_kept` hands over once the
        capture ends. Nothing runs while it is recorded."""
        native.begin_capture()
        try:
            body()
        except BaseException:
            take_kept()
            with suppress(CUDAError):
                native.end_capture()
            raise
        return cls(native.end_capture(), take_kept())

    def launch(self, native: CoreStream) -> None:
        """Queue one replay on `native`, without waiting for it."""
        self.native.launch(native)
