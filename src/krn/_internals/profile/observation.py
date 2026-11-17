"""What one side of a comparison did on its timed call, as its runner measured it, for the admission gate to check."""

from krn._internals.dataclass import value

from .workload import AllocationPolicy


@value
class Observation:
    """The facts of one timed call that decide whether its timing may be compared.

    candidate: the label of the side, as its `Candidate` names it.
    arithmetic: the dtype its product was computed in.
    overflowed: whether an output overflowed during the timed call.
    allocation: where the timed call got its output buffers.
    layout_conversions: the operands whose layout the call converted; empty when it converted none.
    excess: the largest tolerance ratio of its outputs, from `Acceptance.excess`; at most 1 is within acceptance.
    """

    candidate: str
    arithmetic: str
    overflowed: bool
    allocation: AllocationPolicy
    layout_conversions: tuple[str, ...]
    excess: float

    def __post_init__(self) -> None:
        if not self.excess >= 0:
            raise ValueError(f"Observation.excess must be >= 0, got {self.excess}")
