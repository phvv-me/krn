from enum import StrEnum, auto

from .._internals.dataclass import value


class Reproducibility(StrEnum):
    """Native runs each routine's normal arithmetic, and repeatable repeats its bits on the same device."""

    NATIVE = auto()
    """Each routine's normal arithmetic. It promises no bits that hold across hardware, and none that hold across shapes
    (a batch, a tile or a layout): a routine may reorder a reduction for its own target."""
    REPEATABLE = auto()


class ReductionOrder(StrEnum):
    """The order a reduction sums in: the routine's own, or a pinned tree."""

    ROUTINE = auto()
    PINNED = auto()


@value
class NumericContract:
    """What a kernel promises about its bits, and the order that keeps the promise."""

    reproducibility: Reproducibility = Reproducibility.NATIVE

    @property
    def reduction_order(self) -> ReductionOrder:
        return ReductionOrder.ROUTINE if self.reproducibility is Reproducibility.NATIVE else ReductionOrder.PINNED

    def __str__(self) -> str:
        return self.reproducibility
