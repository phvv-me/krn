"""Choose how many lanes and warps share a row from packed dimensions, without reading device buffers."""

from math import ceil

from .._internals.dataclass import node
from ..facts.targets import CPU, Feature, Target

WARPS_PER_UNIT = 16


@node
class RowWork:
    rows: int
    slots: int
    longest: int

    @property
    def extent(self) -> int:
        """Longest declared row or the integer mean if larger."""
        return max(self.longest, self.slots // self.rows) if self.rows > 0 else 0

    @property
    def uneven(self) -> bool:
        """The longest packed row exceeds the mean number of physical slots."""
        return self.rows * self.longest > self.slots

    def reaches(self, minimum: int) -> bool:
        """Use the mean as a floor when the packing hint is missing or stale."""
        return self.rows > 0 and self.extent >= minimum


@node
class Split:
    """How many warps may share a row.

    keys: slots a warp reads in one update. room: warps the device keeps busy for each row, 0 where unknown.
    most: warps whose partial results the shared memory of a block can merge."""

    keys: int = 1
    room: float = 0.0
    most: int = 8

    def doublings(self, extent: int) -> int:
        """How often a row of `extent` slots doubles its warps, up to eight of them.

        Twice the warps need four times the slots, since each reads half as much and the merge has twice the parts."""
        if not self.room:
            return 0
        shares = (parts for parts in (2, 4, 8) if parts <= self.most)
        return sum(extent >= max(n * min(self.keys, 8), ceil(n**2 * self.keys / self.room)) for n in shares)


def spare_warps(units: int, rows: int) -> float:
    """Warps the device keeps busy for each row, 0 where its compute units are unknown."""
    return WARPS_PER_UNIT * units / max(rows, 1)


def partition_rows(target: Target, work: RowWork, split: Split, *, threshold: int = 1) -> int:
    """The lanes of a row: a warp and more of them by `split`, or a thread for rows under `threshold` slots."""
    cooperative = not isinstance(target, CPU) and target.has(Feature.WARP_SHUFFLE)
    if not cooperative or work.extent < threshold:
        return 1
    return target.warp_size << split.doublings(work.extent)
