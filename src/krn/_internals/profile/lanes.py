"""The lanes a timing is reported in: what a comparison holds fixed, who wrote the kernel that ran, and which vendor
libraries its call reached.

Only a candidate krn's compiler wrote, calling no vendor library, counts as krn support, so an upstream demonstration or
a vendor call cannot be cited as krn's own result.
"""

from enum import StrEnum, auto
from functools import cached_property

from krn._internals.dataclass import value


class Control(StrEnum):
    """What a comparison holds fixed: one algorithm and schedule on both sides, or each side's shipped default settings
    with no search. A comparison of tuned sides is a `TunedComparison`, which carries the budget they both spent."""

    ALGORITHM = auto()
    DEFAULTS = auto()


class Provenance(StrEnum):
    """Who wrote the kernel that runs: krn's compiler, a krn adapter over an upstream compiler, or the upstream
    project's own kernel run as shipped."""

    KRN = auto()
    ADAPTER = auto()
    UPSTREAM = auto()


@value
class Candidate:
    """One timed side of a comparison.

    name: a label for reports.
    provenance: who wrote the kernel that runs.
    vendor_calls: the vendor libraries the timed call dispatches to (cuBLAS, cuDNN, MPS, ...); empty when it calls none.
    """

    name: str
    provenance: Provenance
    vendor_calls: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(not call.strip() for call in self.vendor_calls):
            raise ValueError(f"Candidate {self.name!r} vendor_calls must name each library, got {self.vendor_calls}")

    @cached_property
    def counts_as_krn_support(self) -> bool:
        """Only code krn's compiler wrote, calling no vendor library, is krn support."""
        return self.provenance is Provenance.KRN and not self.vendor_calls


@value
class Comparison:
    """Two candidates timed under one control.

    control: ALGORITHM when both sides hold one algorithm and schedule, DEFAULTS when each runs its shipped settings.
    candidate: the side the comparison is about.
    baseline: the side it is measured against.
    """

    control: Control
    candidate: Candidate
    baseline: Candidate
