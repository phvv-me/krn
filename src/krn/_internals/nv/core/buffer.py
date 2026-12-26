from cuda.core import Buffer

from ..native_buffer import NativeBuffer
from .stream import CoreStream


class CoreBuffer(NativeBuffer):
    """Device memory of a `cuda.core` buffer, freed when the buffer is collected."""

    def __init__(self, core: Buffer) -> None:
        self.core = core
        self._handle = int(core.handle)

    @property
    def handle(self) -> int:
        return self._handle

    def free(self, stream: CoreStream) -> None:
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a cuda.core buffer frees on a cuda.core stream, not {type(stream).__name__}")
        self.core.close(stream.core)
