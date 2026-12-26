from enum import StrEnum, auto

from .._internals.dataclass import value


class Reproducibility(StrEnum):
    """Native runs each routine's normal arithmetic, and repeatable repeats its bits on the same device."""

    NATIVE = auto()
    """Each routine's normal arithmetic. It promises no bits that hold across hardware, and none that hold across shapes
    (a batch, a tile or a layout): a routine may reorder a reduction for its own target."""
    REPEATABLE = auto()

    @property
    def rank(self) -> int:
        """Position in the strength order: a later member is a stronger request."""
        return list(type(self)).index(self)


class Contraction(StrEnum):
    """Whether the compiler may fuse a multiply and an add. Only NONE is a permission; the others describe a target."""

    NONE = auto()
    FUSED = auto()
    UNSPECIFIED = auto()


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

    @property
    def key(self) -> str:
        """Every field as a cache key part, so two contracts that differ never share a stored winner."""
        return self.reproducibility

    def __str__(self) -> str:
        return self.reproducibility
