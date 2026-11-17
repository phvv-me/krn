"""The numerical contract's vocabulary: how strictly a launch repeats its bits and which changes keep them equal."""

from dataclasses import field
from enum import STRICT, Flag, StrEnum, auto
from typing import TYPE_CHECKING, Self

from krn._internals.dataclass import value

from ..errors import CaptureError

if TYPE_CHECKING:
    from krn.runtime.settings import Numerics


class Reproducibility(StrEnum):
    """Native runs each routine's normal arithmetic; repeatable repeats bits under a declared envelope; portable
    repeats them across a named set of targets, operations and dtypes."""

    NATIVE = auto()
    """Each routine's normal arithmetic. It promises no bits that hold across hardware, and none that hold across shapes
    (a batch, a tile or a layout): a routine may reorder a reduction for its own target."""
    REPEATABLE = auto()
    PORTABLE = auto()

    @property
    def rank(self) -> int:
        """Position in the strength order: a later member is a stronger request."""
        return list(type(self)).index(self)


class Invariance(Flag, boundary=STRICT):
    """Changes that leave the output bit equal for the same logical inputs; a claim never covers a change of the
    reduction length, which changes the problem."""

    BATCH = auto()
    """One row gives the same bits alone and inside a larger batch of rows."""
    LAYOUT = auto()
    """The same logical tensor gives the same bits under another memory layout: strides, padding or alignment."""
    TILING = auto()
    """The same bits for any tile shape of the launch that covers the same logical elements."""
    PARTITION = auto()
    """The same bits however the work is split across threads, blocks, clusters or streams."""
    SOFTWARE = auto()
    """The same bits after a compiler, driver or library upgrade on the same target."""


class Contraction(StrEnum):
    """Whether the compiler may fuse a multiply and an add. Only NONE is a permission; the others describe a target."""

    NONE = auto()
    FUSED = auto()
    UNSPECIFIED = auto()


class ReductionOrder(StrEnum):
    """The order a reduction sums in: the routine's own, a pinned tree, or one canonical order."""

    ROUTINE = auto()
    PINNED = auto()
    CANONICAL = auto()


_SHAPE = Invariance.BATCH | Invariance.TILING | Invariance.PARTITION


@value
class NumericContract:
    """What a kernel promises about its bits, and the permissions and order that keep the promise."""

    reproducibility: Reproducibility = Reproducibility.NATIVE
    invariance: Invariance = field(default=Invariance(0))
    contraction: Contraction = Contraction.NONE
    reduction_order: ReductionOrder = ReductionOrder.ROUTINE

    @classmethod
    def of(cls, numerics: Numerics) -> Self:
        """The contract a settings group requests. The reduction order follows from the request, never set by hand."""
        if numerics.reproducibility is Reproducibility.PORTABLE or numerics.invariance & _SHAPE:
            order = ReductionOrder.CANONICAL
        elif numerics.reproducibility is Reproducibility.REPEATABLE:
            order = ReductionOrder.PINNED
        else:
            order = ReductionOrder.ROUTINE
        return cls(reproducibility=numerics.reproducibility, invariance=numerics.invariance, reduction_order=order)

    def validate(self) -> None:
        """Reject a contract whose parts contradict each other; the message names every field involved."""
        if self.contraction is not Contraction.NONE:
            raise CaptureError(
                None, f"contraction={self.contraction} cannot be requested: no kernel may fuse a multiply and an add"
            )
        if self.reproducibility is Reproducibility.REPEATABLE and self.reduction_order is ReductionOrder.ROUTINE:
            raise CaptureError(
                None, "reproducibility=repeatable needs reduction_order=pinned or canonical, not routine"
            )
        if (self.reproducibility is Reproducibility.PORTABLE or self.invariance & _SHAPE) and (
            self.reduction_order is not ReductionOrder.CANONICAL
        ):
            raise CaptureError(
                None,
                f"reproducibility={self.reproducibility} or invariance={self.invariance} needs "
                f"reduction_order=canonical, not {self.reduction_order}",
            )

    @property
    def key(self) -> str:
        """Every field as a cache key part, so two contracts that differ anywhere never share a stored winner."""
        return f"{self.reproducibility}|{self.invariance.value}|{self.contraction}|{self.reduction_order}"

    def __str__(self) -> str:
        """The request and the invariances; the order and contraction boundaries are their own inspection lines."""
        flags = (
            "|".join(name.lower() for name, flag in Invariance.__members__.items() if flag in self.invariance) or "none"
        )
        return f"{self.reproducibility}, invariance {flags}"
