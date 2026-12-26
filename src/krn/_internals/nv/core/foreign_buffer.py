import numpy as np
from cuda.core import Buffer

from ...dlpack_abi import Lease
from ..native_buffer import NativeBuffer
from .stream import CoreStream


class ForeignBuffer(NativeBuffer):
    """Memory another exporter allocated: addressed without freeing it, and kept alive by its owner, the lease on the
    exporter's tensor (whose deleter frees the memory when krn releases the buffer) or a host array read in place."""

    def __init__(self, address: int, nbytes: int, owner: Lease | np.ndarray) -> None:
        self.core = Buffer.from_handle(address, nbytes, owner=owner)

    @property
    def handle(self) -> int:
        return int(self.core.handle)

    def free(self, stream: CoreStream) -> None:
        """Nothing: the exporter frees its memory once krn releases the lease."""
