"""The frozen contract of a benchmark: what is timed, on which inputs, to what accuracy and within which budgets.

A `Workload` is registered before anything is timed, and its `identity` is the digest that comparisons check, so a
timing is only ever set against a timing of the same contract.
"""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict
from enum import StrEnum, auto
from functools import cached_property

from krn._internals.dataclass import value


class AllocationPolicy(StrEnum):
    """Where a timed call gets its output buffers."""

    PREALLOCATED = auto()
    PER_CALL = auto()


@value
class Acceptance:
    """The tolerance a result must meet before its timing counts: |got - want| <= atol + rtol * |want|.

    rtol and atol are finite and non-negative; both zero asks for bit-exact results.
    """

    rtol: float
    atol: float

    def __post_init__(self) -> None:
        for field, tolerance in (("rtol", self.rtol), ("atol", self.atol)):
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError(f"Acceptance.{field} must be finite and >= 0, got {tolerance}")

    def excess(self, got: Sequence[float], want: Sequence[float]) -> float:
        """The largest |got - want| / (atol + rtol * |want|) over the pairs, at most 1 when every pair is accepted.

        A pair that is equal scores 0; a NaN or a differing pair with a zero tolerance scores inf.
        """
        return max((self._ratio(g, w) for g, w in zip(got, want, strict=True)), default=0.0)

    def _ratio(self, got: float, want: float) -> float:
        if got == want:
            return 0.0
        error = abs(got - want)
        allowed = self.atol + self.rtol * abs(want)
        if math.isnan(error) or allowed == 0:
            return math.inf
        return error / allowed


@value
class Operand:
    """One input or output of a workload, with the shape, dtype, layout and storage the timing depends on."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    layout: str
    storage: str

    def __post_init__(self) -> None:
        if not all(dim >= 1 for dim in self.shape):
            raise ValueError(f"Operand {self.name!r} shape must have every dimension >= 1, got {self.shape}")


@value
class TuningBudget:
    """The limits a search may spend, declared before the search starts.

    seconds: the wall-clock deadline that charges proposal, compilation, validation and timing together; finite and > 0.
    trials: the candidates that may be timed; at least 1.
    """

    seconds: float
    trials: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError(f"TuningBudget.seconds must be finite and > 0, got {self.seconds}")
        if self.trials < 1:
            raise ValueError(f"TuningBudget.trials must be >= 1, got {self.trials}")


@value
class Workload:
    """The frozen contract of one benchmark.

    name: a label for reports; it does not enter the identity.
    source: the kernel source text, which the identity digests.
    operands: every input and output of the call.
    arithmetic: the dtype the arithmetic is done in.
    acceptance: the tolerance results must meet before their timing counts.
    allocation: where the timed call gets its outputs.
    target: the device or host the workload is timed on.
    workspace_bytes: scratch memory the call may use.
    tuning: the budget a search may spend before the timing starts, or None when each side runs its default settings.
    """

    name: str
    source: str
    operands: tuple[Operand, ...]
    arithmetic: str
    acceptance: Acceptance
    allocation: AllocationPolicy
    target: str
    workspace_bytes: int
    tuning: TuningBudget | None

    def __post_init__(self) -> None:
        if self.workspace_bytes < 0:
            raise ValueError(f"Workload.workspace_bytes must be >= 0, got {self.workspace_bytes}")

    @cached_property
    def identity(self) -> str:
        """The sha256 digest of every field but the label, in canonical JSON."""
        contract = {key: field for key, field in asdict(self).items() if key != "name"}
        return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
