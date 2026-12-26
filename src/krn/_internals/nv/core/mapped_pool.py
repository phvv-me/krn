import sys

from cuda.bindings import driver as cu

from ....runtime.shared_pool import SharedBufferPool
from ..status import check

MAPPED = int(cu.CU_MEMHOSTALLOC_DEVICEMAP) | int(cu.CU_MEMHOSTALLOC_PORTABLE)


def _mapped(nbytes: int) -> tuple[int, int]:
    """A page-locked allocation mapped into the device: its host address and its device address."""
    status, host = cu.cuMemHostAlloc(nbytes, MAPPED)
    check(status, "cuMemHostAlloc")
    status, device = cu.cuMemHostGetDevicePointer(host, 0)
    check(status, "cuMemHostGetDevicePointer")
    return int(host), int(device)


class MappedPool(SharedBufferPool[tuple[int, int]]):
    """Idle mapped buffers by byte length. Freeing page-locked memory waits for the whole device, and a buffer is only
    its two addresses, so every released buffer is kept for the next launch of its size."""

    def __init__(self) -> None:
        super().__init__(_mapped)

    def _limit(self, nbytes: int) -> int:
        return sys.maxsize
