from dataclasses import dataclass

from krn.ops.routes import Work


@dataclass(frozen=True, slots=True)
class Cell:
    """One problem of the sweep; `made` is the bytes a call allocates, which bound a timed batch."""

    function: str
    kind: str
    shape: tuple[int, ...]
    work: Work
    made: int = 0
