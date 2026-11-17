"""What the Apple GPU did between two samples of its counters."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Self

from ..._internals.dataclass import value


@value
class GPUActivity:
    """The energy the GPU used and the time it spent at each clock, between two samples.

    seconds: the host time between them.
    joules: the energy the GPU used, None where the energy channel gave none.
    residency: (clock in MHz, share of the time) for each performance state the GPU spent time in, slowest first; the
        clock 0 is the GPU powered off.
    """

    seconds: float
    joules: float | None
    residency: tuple[tuple[float, float], ...]

    @classmethod
    def merged(cls, slices: Sequence[Self]) -> Self:
        """The whole window of consecutive slices: their time and energy added, their clocks weighted by time."""
        seconds = sum(each.seconds for each in slices)
        spent: defaultdict[float, float] = defaultdict(float)
        for each in slices:
            for clock, share in each.residency:
                spent[clock] += share * each.seconds
        used = [each.joules for each in slices if each.joules is not None]
        return cls(
            seconds=seconds,
            joules=sum(used) if len(used) == len(slices) else None,
            residency=tuple((clock, spent[clock] / seconds) for clock in sorted(spent)) if seconds else (),
        )

    @property
    def clock_mhz(self) -> float | None:
        """The mean clock over the time the GPU was on, None when it was off throughout."""
        running = sum(share for clock, share in self.residency if clock)
        return sum(clock * share for clock, share in self.residency) / running if running else None

    @property
    def watts(self) -> float | None:
        return None if self.joules is None or self.seconds <= 0 else self.joules / self.seconds
