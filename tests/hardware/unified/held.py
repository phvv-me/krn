from krn._internals.cuda.native_buffer import NativeBuffer
from krn._internals.cuda.native_stream import NativeStream


class Held(NativeBuffer):
    """Memory the probe allocated and frees itself; krn only reads its address."""

    @property
    def handle(self) -> int:
        return self.address

    def __init__(self, address: int) -> None:
        self.address = address

    def free(self, stream: NativeStream) -> None:
        """Nothing: the probe frees what it allocated."""
