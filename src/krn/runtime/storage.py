from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .api import Stream


class TensorStorage:
    """One allocation, which every view of a tensor shares: the `address` a launch passes for it, whether a kernel may
    store to it, and the stream whose queued work last wrote it, so a write through any view is seen by every read.

    held: the host array whose memory this is, where a tensor shares it."""

    held: np.ndarray | None = None
    producer: Stream | None = None

    def __init__(self, address: int, *, writable: bool = True) -> None:
        self.address, self.writable = address, writable
