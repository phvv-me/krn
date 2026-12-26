"""What a launch costs, from the numbers measured once of its device (`krn.hw.pace`) and never by a timing."""

from collections.abc import Iterable
from math import ceil

from .._internals.dataclass import value
from ..hw.pace import Pace, at
from ..hw.pace_table import Curve

OVERLAP = 3.25
RESIDENT = 16
"""The blocks that a compute unit is taken to run at once."""


@value
class Load:
    """What one launch asks of a device.

    blocks: the blocks of its grid.
    waits: reads its slowest warp waits for one after the other.
    chain: instructions that warp runs one after the other.
    issued: instructions the warps of a block issue between them.
    moved: bytes a block reads.
    held: bytes that the blocks of a stack read, each counted once.
    stacks: the parts of the grid that share no bytes and run one after another, as the heads of attention do."""

    blocks: int
    waits: float
    chain: float
    issued: float
    moved: float
    held: float
    stacks: int = 1

    def reads(self, curve: Curve, units: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """The share of the reads and the value of `curve` for each of the two places the bytes come from.

        A byte is first read from where the bytes of all stacks lie. Later reads find it where those of the running
        blocks do, whose stacks are few: 16 heads of 10 MB of keys are read from an M5 Ultra's cache, not its memory."""
        whole, running = self.held * self.stacks, min(units * RESIDENT / self.blocks, 1)
        near = self.held * min(self.stacks, 1 + self.stacks * running)
        fresh = min(whole / (self.blocks * self.moved), 1) if self.moved else 1.0
        return (fresh, at(curve, whole)), (1 - fresh, at(curve, near))

    def seconds(self, pace: Pace, units: int) -> float:
        """The launch, then the longest of four things that run at once.

        They are its slowest warp, its busiest unit's instructions, that unit's reads and the reads of all units. The
        shorter ones add a little, as powers do."""
        busiest = max(ceil(self.blocks / units), 1)
        wait = sum(share * latency for share, latency in self.reads(pace.read, units))
        alone, together = (
            sum(share / rate for share, rate in self.reads(curve, units)) for curve in (pace.unit, pace.device)
        )
        spent = (
            self.waits * wait + self.chain * pace.chain,
            busiest * self.issued / pace.issue,
            busiest * self.moved * alone,
            self.blocks * self.moved * together,
        )
        return pace.launch * 1e-6 + sum(each**OVERLAP for each in spent) ** (1 / OVERLAP) * 1e-9


def seconds(loads: Iterable[Load], pace: Pace, units: int) -> float:
    """What launches take that run one after another."""
    return sum(load.seconds(pace, units) for load in loads)
