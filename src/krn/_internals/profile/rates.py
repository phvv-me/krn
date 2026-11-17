"""The rate records of the hardware ceilings: a theoretical peak, a sustained microbenchmark rate and a useful
application rate are kinds of their own, so each is stored with the precision, sparsity, clock and unit it was derived
or measured under.

A `Rate` keeps its amount in base units per second (FLOP/s, OP/s or B/s), never a scaled unit such as GFLOP/s, so no
scale is implied. A dtype name is one of the keys of `krn.facts.peaks`.
"""

from enum import StrEnum, auto
from math import isfinite

from krn._internals.dataclass import value
from krn.hw.peaks import PeakSource


class RateKind(StrEnum):
    """THEORETICAL is a published or table ceiling, SUSTAINED the best a microbenchmark holds, and USEFUL what an
    application achieves counting only its own work."""

    THEORETICAL = auto()
    SUSTAINED = auto()
    USEFUL = auto()


class Sparsity(StrEnum):
    DENSE = auto()
    SPARSE = auto()


class RateUnit(StrEnum):
    FLOP_PER_S = "FLOP/s"
    OP_PER_S = "OP/s"
    BYTE_PER_S = "B/s"


@value
class Clock:
    """A clock in MHz and where that number came from: TABLE for a published clock, LIBRARY for a driver-reported one,
    MEASURED for one sampled during the run."""

    mhz: float
    source: PeakSource

    def __post_init__(self) -> None:
        if not isfinite(self.mhz) or self.mhz <= 0:
            raise ValueError(f"Clock.mhz must be finite and > 0, got {self.mhz}")


@value
class Rate:
    """One stored rate with the operation it measures and the provenance of its number.

    kind: what the rate is; a THEORETICAL rate comes from a table or the driver, a SUSTAINED or USEFUL rate is measured.
    amount: the rate in `unit` per second, finite and > 0.
    unit: FLOP/s or OP/s for a compute rate, B/s for a data-movement rate.
    operand: the input dtype of a compute rate, or None for a data-movement rate.
    accumulator: the dtype the products are summed in; None for a data-movement rate.
    output: the dtype written; None for a data-movement rate.
    sparsity: dense or sparse mode of the operation.
    operations_per_fma: the operations one multiply-add counts as, 2 for a FLOP count and 1 for an FMA count; None for a
    data-movement rate.
    clock: the clock the rate was derived from or measured at, when it is known.
    source: where the amount came from.
    """

    kind: RateKind
    amount: float
    unit: RateUnit
    operand: str | None
    accumulator: str | None
    output: str | None
    sparsity: Sparsity
    operations_per_fma: int | None
    clock: Clock | None
    source: PeakSource

    def __post_init__(self) -> None:
        if not isfinite(self.amount) or self.amount <= 0:
            raise ValueError(f"Rate.amount must be finite and > 0, got {self.amount}")
        if self.kind is RateKind.THEORETICAL and self.source is PeakSource.MEASURED:
            raise ValueError("a THEORETICAL rate comes from a table or the driver, so its source is not MEASURED")
        if self.kind is not RateKind.THEORETICAL and self.source is not PeakSource.MEASURED:
            raise ValueError(f"a {self.kind} rate is measured, so its source is MEASURED, got {self.source}")
        if self.operand is None:
            names_operation = any(x is not None for x in (self.accumulator, self.output, self.operations_per_fma))
            if self.unit is not RateUnit.BYTE_PER_S or names_operation:
                raise ValueError(
                    "a data-movement rate counts B/s and names no accumulator, output or operations_per_fma"
                )
        elif self.unit is RateUnit.BYTE_PER_S:
            raise ValueError("a compute rate counts FLOP/s or OP/s, not B/s")
        elif self.accumulator is None or self.output is None or self.operations_per_fma is None:
            raise ValueError("a compute rate names its accumulator, output and operations_per_fma")
        elif self.operations_per_fma < 1:
            raise ValueError(f"Rate.operations_per_fma must be >= 1, got {self.operations_per_fma}")
