"""The CUDA context a thread drives a device through.

A thread has one current context at a time, and a call on a thread whose current context is another one fails with
CUDA_ERROR_INVALID_CONTEXT. Another library may make its own context current on a thread that a device already bound,
so a binding is never trusted for good: each driver boundary reads the thread's current context and binds the device's
only when it differs. A program can then be compiled, loaded and launched from any thread a program runs on, and
alternating between devices on one thread keeps each call in its own context.
"""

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
        self._handle: int | None = None  # learned by the first bind, which leaves the device's context current

    def activate(self) -> None:
        """One driver read per call, and a bind only when the thread's current context is not this device's."""
        if self._current() == self._handle:
            return
        self._bind()
        self._handle = self._current()
