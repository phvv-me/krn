"""A version's standing in one cell of a leaderboard (`board.py`)."""

from .._values import value
from .enums import Regime


@value
class Standing:
    """One version in one cell: its typical time in nanoseconds with its HDI, and its share of fastest draws.

    `bytes` is what the cell's call moves and `memory_mib` the median of the most device memory its processes held."""

    device: str
    example: str
    dtype: str
    size_class: str
    harness: str
    regime: Regime
    bytes: float
    version: str
    ns: float
    low_ns: float
    high_ns: float
    fastest: float
    memory_mib: float | None

    @property
    def gb_s(self) -> float:
        """The bandwidth the typical time gives the cell's bytes."""
        return self.bytes / self.ns
