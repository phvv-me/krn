"""An Apple GPU's clock: a fill of a large private buffer flushes the caches, and the queues it knows synchronize."""

from ..protocol import Flush
from .timer import Timer

try:
    import torch
except ImportError:  # no torch here: the MPS synchronize is not used
    torch = None

try:
    import Foundation
    import Metal
except ImportError:  # no PyObjC Metal on this host: the Metal timer is never selected
    Foundation = Metal = None

_FLUSH_BYTES = 512 * 2**20


class MetalTimer(Timer):
    """A fill of a 512 MiB private buffer flushes the caches. Synchronization waits for torch's MPS queue when torch is
    imported, and always for an empty command buffer on the queue of this timer."""

    flush_kind = Flush.FILL

    def __init__(self) -> None:
        if Metal is None or Foundation is None:
            raise RuntimeError("the Metal timer needs PyObjC Metal")
        device = Metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise RuntimeError("no system default Metal device")
        self._nbytes = _FLUSH_BYTES
        self._queue = device.newCommandQueue()
        buffer = device.newBufferWithLength_options_(_FLUSH_BYTES, Metal.MTLResourceStorageModePrivate)
        if buffer is None:
            raise RuntimeError("no Metal buffer for the cache flush")
        self._buffer = buffer
        self._whole = Foundation.NSMakeRange(0, _FLUSH_BYTES)

    def flush(self) -> None:
        command = self._queue.commandBuffer()
        encoder = command.blitCommandEncoder()
        encoder.fillBuffer_range_value_(self._buffer, self._whole, 0)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()

    def synchronize(self) -> None:
        """Return once torch's MPS queue and this timer's own queue are idle.

        Metal orders work within one queue only, so a version whose work sits on a third queue must synchronize that
        work inside its own call."""
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.synchronize()
        command = self._queue.commandBuffer()
        command.commit()
        command.waitUntilCompleted()
