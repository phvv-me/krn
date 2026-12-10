from .._devices.allocation import Allocation
from .permission import OWNED, Permission


class TensorStorage:
    """Who allocated a tensor's memory and what a kernel may do with it, shared by every view of it. Each backend's
    record adds what its own memory needs, such as the stream that last wrote it."""

    def __init__(self, allocation: Allocation, permission: Permission = OWNED) -> None:
        self.allocation, self.permission = allocation, permission
