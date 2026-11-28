"""The record that a device tensor and every view of it share."""

from .._devices.allocation import Allocation
from .permission import Permission


class TensorStorage:
    """Who allocated a tensor's memory and what a kernel may do with it, shared by every view of it. Each backend's
    record adds what its own memory needs, such as the stream that last wrote it."""

    def __init__(self, allocation: Allocation, permission: Permission | None = None) -> None:
        self.allocation = allocation
        self.permission = Permission() if permission is None else permission
