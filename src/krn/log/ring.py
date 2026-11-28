from functools import cached_property

from .._internals.dataclass import value
from .._internals.records import envelope_size


@value
class Ring:
    """Where a launch of `kernel` writes: `capacity` records of `slots` argument slots each, and the kernel's source."""

    kernel: str
    file: str
    line: int
    capacity: int
    slots: int
    launch: int
    target: str

    @cached_property
    def record_bytes(self) -> int:
        return envelope_size(self.slots)
