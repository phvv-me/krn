from collections.abc import Callable


class ThreadContext:
    """A device's context, bound by `bind` on a thread whose current context is not the device's.

    bind: makes the device's primary context current on the calling thread.
    current: the handle of the context current on the calling thread, 0 for none.

    Every bind makes the same primary context current, so the handle the first bind leaves current is the device's on
    every thread, and the handle is learned rather than queried from the driver.
    """

    def __init__(self, bind: Callable[[], None], current: Callable[[], int]) -> None:
        self._bind, self._current = bind, current
        self._handle: int | None = None

    def activate(self) -> None:
        """One driver read per call, and a bind only when the thread's current context is not this device's."""
        if self._current() == self._handle:
            return
        self._bind()
        self._handle = self._current()
