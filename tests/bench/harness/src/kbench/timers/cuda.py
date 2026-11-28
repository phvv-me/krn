"""A CUDA card's clock: a memset larger than its L2 flushes the caches, and the context synchronizes."""

from ..protocol import Flush
from .timer import Timer

try:
    from cuda.core import Device as CoreDevice
    from krn.profile.providers.nv.bindings import driver as cu
except ImportError:  # no cuda-core on this host: the CUDA timer is never selected
    cu = CoreDevice = None

_FLUSH_FLOOR = 256 * 2**20
_FLUSH_L2_MULTIPLE = 4


class CUDATimer(Timer):
    """A memset of max(256 MiB, 4 x L2) flushes the caches of the card at CUDA-visible `index`, and the context
    synchronizes. It has no device time: kbench's callees report the host clock, and krn's timer adds its own window."""

    flush_kind = Flush.MEMSET

    def __init__(self, index: int = 0) -> None:
        if cu is None or CoreDevice is None:
            raise RuntimeError("the CUDA timer needs cuda-core and cuda-bindings")
        self._driver = cu  # narrowed here, where the guard above proves the imports present
        self._index = index
        core = CoreDevice(index)
        core.set_current()
        self._nbytes = max(_FLUSH_FLOOR, _FLUSH_L2_MULTIPLE * core.properties.l2_cache_size)
        self._stream = core.create_stream()
        self._buffer = core.allocate(self._nbytes, stream=self._stream)

    def flush(self) -> None:
        status = self._driver.cuMemsetD8Async(int(self._buffer.handle), 0, self._nbytes, self._stream.handle)[0]
        if status != self._driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD8Async failed with {status}")
        self.synchronize()

    def synchronize(self) -> None:
        status = self._driver.cuCtxSynchronize()[0]
        if status != self._driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuCtxSynchronize failed with {status}")
