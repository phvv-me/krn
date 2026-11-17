"""The ring one launch writes: a fixed number of records, and a head counter that counts every call, kept or not."""

from functools import cached_property

from krn._internals.dataclass import value

from .._internals.records import envelope_size


@value
class Ring:
    """Where a launch of `kernel` writes: `capacity` records of `slots` argument slots each, and the kernel's source.

    `launch` numbers the launch on the host and `target` names the architecture it runs on; every record carries both.
    The device adds one to the head counter for every call, and a call past the capacity writes nothing. So the host
    reads the dropped count as the head minus the records kept, and never loses a drop silently.
    """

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
