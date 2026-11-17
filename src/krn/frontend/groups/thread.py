"""The thread: its coordinates in the block (`threadIdx`), the fences that order its own memory writes, and the clocks.

Read an axis straight from the call, `thread.index().x`. Capture lowers every call here at its call site, so each body
refuses the host call by name."""

from krn.types.numbers.integer import u32, u64

from ..declarations import intercepted_by_capture
from ..scopes import Dim3


def index() -> Dim3:
    """Coordinates of this thread inside its block."""
    intercepted_by_capture("thread.index")


def fence_block() -> None:
    """Order this thread's writes for the block before its later memory operations."""
    intercepted_by_capture("thread.fence_block")


def fence_device() -> None:
    """Order this thread's writes for the device before its later memory operations."""
    intercepted_by_capture("thread.fence_device")


def fence_system() -> None:
    """Order this thread's writes across devices and the host."""
    intercepted_by_capture("thread.fence_system")


def fence_acq_rel_block() -> None:
    """Acquire-release ordering of this thread's memory operations for the block."""
    intercepted_by_capture("thread.fence_acq_rel_block")


def fence_acq_rel_device() -> None:
    """Acquire-release ordering of this thread's memory operations for the device."""
    intercepted_by_capture("thread.fence_acq_rel_device")


def fence_acq_rel_system() -> None:
    """Acquire-release ordering of this thread's memory operations across devices and the host."""
    intercepted_by_capture("thread.fence_acq_rel_system")


def fence_proxy_async() -> None:
    """Order this thread's generic-proxy accesses before its async-proxy ones, such as a bulk copy (sm_90a)."""
    intercepted_by_capture("thread.fence_proxy_async")


def clock() -> u32:
    """Low 32 bits of this SM's cycle counter. The counter is per SM, so compare two reads on one thread only."""
    intercepted_by_capture("thread.clock")


def clock64() -> u64:
    """This SM's 64-bit cycle counter. The counter is per SM, so compare two reads on one thread only."""
    intercepted_by_capture("thread.clock64")


def globaltimer() -> u64:
    """The device's nanosecond timer, which every SM shares, so reads on different threads compare."""
    intercepted_by_capture("thread.globaltimer")
