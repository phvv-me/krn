from typing import TYPE_CHECKING

import numpy as np

from .._devices.allocation import Allocation
from .permission import OWNED, Permission

if TYPE_CHECKING:
    from ..frontend.memory import SupportsDLPack
    from .api import Stream


class TensorStorage:
    """One allocation, which every view of a tensor shares: who made it, what a kernel may do with it, the `address` a
    launch passes for it, and the stream whose queued work last wrote it, so a write through any view is seen by every
    read. An import that shares host memory also holds the exporter and its array."""

    held: tuple[SupportsDLPack, np.ndarray] | None = None
    producer: Stream | None = None

    def __init__(self, allocation: Allocation, address: int, permission: Permission = OWNED) -> None:
        self.allocation, self.address, self.permission = allocation, address, permission
