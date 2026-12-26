from functools import cache
from itertools import pairwise
from math import log2

from .._internals.dataclass import value
from ..facts.targets import registry
from .pace_table import MEASURED, SIZES, Curve

KIB = 1024


@value
class Pace:
    """What no driver reports of a device, by which a launch is priced before it runs.

    units: the compute units of the device it was measured on.
    launch: microseconds a launch adds behind one it waits for.
    queue: microseconds the host takes to queue a launch.
    chain: nanoseconds an instruction takes that waits for the one before.
    issue: instructions a unit issues a nanosecond, each for a whole warp.
    work: nanoseconds a block takes for one elementwise operation on a value of a row that it walks.
    read: nanoseconds a read takes whose address the read before gave, by the KiB those reads roam over.
    unit: GB/s a compute unit streams alone, by the KiB it streams.
    device: GB/s all units stream together, by the KiB of all."""

    units: int
    launch: float
    queue: float
    chain: float
    issue: float
    work: float
    read: Curve
    unit: Curve
    device: Curve

    @classmethod
    @cache
    def of(cls, arch: str) -> Pace:
        """What `tests/hardware/heuristics/pace.py` measured on `arch`, or on its vendor's nearest generation."""
        targets = registry()
        vendor, own = targets[arch].vendor, targets[arch].generation or 0
        near = [name for name in MEASURED if targets[name].vendor == vendor]
        if not near:
            raise LookupError(f"no {vendor} device was measured: run tests/hardware/heuristics/pace.py on one")
        found = arch if arch in near else min(near, key=lambda name: abs((targets[name].generation or 0) - own))
        units, launch, queue, chain, issue, work, read, unit, device = MEASURED[found]
        times = {"launch": launch, "queue": queue, "chain": chain, "issue": issue, "work": work}
        return cls(units=units, read=read, unit=unit, device=device, **times)


def at(curve: Curve, nbytes: float) -> float:
    """The value of `curve` for `nbytes`, by their logarithms between the two sizes around it."""
    sizes = SIZES[-len(curve) :]
    size = max(nbytes / KIB, sizes[0])
    for (low, high), (start, end) in zip(pairwise(sizes), pairwise(curve), strict=True):
        if size <= high:
            share = log2(size / low) / log2(high / low)
            return start ** (1 - share) * end**share
    return curve[-1]
