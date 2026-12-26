"""Choose how many lanes and warps share a row from packed dimensions, without reading device buffers."""

from math import ceil

from .._internals.dataclass import node
from ..facts.targets import CPU, Feature, Target
from ..structure import Constraint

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

    def search_parameters(self, cooperate: bool) -> tuple[tuple[str, int | str], ...]:
        """Describe the checked hint and exact lower bound used for ordered COO."""
        checked = self.longest > 0 and self.rows * self.longest == self.slots
        return (("row_hint_checked", int(checked)), ("row_search", "warp ballot" if cooperate else "binary"))

    def block_rows(self, units: int, small: int, large: int) -> tuple[int, str]:
        """Group more rows when that puts the grid within one block per compute unit."""
        if units <= 0:
            return small, "unknown compute unit count"
        if self.uneven:
            return small, "distribute uneven rows across smaller blocks"
        if small * units < self.rows <= large * units:
            return large, "one block per compute unit suffices with larger blocks"
        return small, "spread rows across smaller blocks"

    def parameters(self) -> tuple[tuple[str, str | int], ...]:
        return (
            ("rows", self.rows),
            ("slots", self.slots),
            ("longest", self.longest),
            ("uneven_rows", int(self.uneven)),
            ("basis", "longest" if self.longest * self.rows >= self.slots else "average"),
        )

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

    def limits(self, work: RowWork) -> tuple[Constraint, ...]:
        """The slots from which two, four and eight warps share a row.

        Twice the warps need four times the slots, since each reads half as much and the merge has twice the parts."""
        return tuple(
            Constraint(name, work.extent, max(parts * min(self.keys, 8), ceil(parts**2 * self.keys / self.room)))
            for name, parts in (("row_split", 2), ("row_four_warps", 4), ("row_eight_warps", 8))
            if self.room and parts <= self.most
        )


@node
class RowSchedule:
    lanes: int
    warp: int
    policy: str
    checks: tuple[Constraint, ...] = ()

    @property
    def parts(self) -> int:
        return max(1, self.lanes // self.warp)

    def parameters(self) -> tuple[tuple[str, int], ...]:
        return (
            ("lanes", self.lanes),
            ("warp", self.warp),
            ("parts", self.parts),
            *(pair for check in self.checks for pair in check.parameters()),
        )


def shared_allocation(payload: int, padding: int | None = None) -> tuple[tuple[str, int], ...]:
    """Report total shared storage and any explicitly reserved padding."""
    total = (("shared_bytes", payload + (padding or 0)),)
    return total if padding is None else (*total, ("shared_padding_bytes", padding))


def statistic_padding(parts: int) -> int:
    """Padding for separate arrays of FP32 maxima and masses aligned to 16 bytes."""
    return 8 * (-parts % 4) if parts > 1 else 0


def spare_warps(units: int, rows: int) -> float:
    """Warps the device keeps busy for each row, 0 where its compute units are unknown."""
    return WARPS_PER_UNIT * units / max(rows, 1)


def partition_rows(
    target: Target, work: RowWork, lanes: int | None, split: Split, *, threshold: int = 1
) -> RowSchedule:
    """A warp a row and more of them by `split`, or a thread for rows under `threshold` slots."""
    cooperative = not isinstance(target, CPU) and target.has(Feature.WARP_SHUFFLE)
    warp = target.warp_size if cooperative else 1
    if lanes is not None:
        options = (1, *(parts * warp for parts in (1, 2, 4, 8))) if cooperative else (1,)
        if type(lanes) is not int or lanes not in options:
            raise ValueError(f"lanes must be one of {options} on {target.arch}")
        return RowSchedule(lanes, warp, "explicit lane count")
    if not cooperative:
        return RowSchedule(1, warp, "serial rows")
    short, limits = Constraint("row_warp", work.extent, minimum=threshold), split.limits(work)
    lanes = warp << sum(check.passed for check in limits) if short.passed else 1
    return RowSchedule(lanes, warp, "twice the warps for four times the slots", (short, *limits))
