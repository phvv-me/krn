"""What a tuned timing spent finding its kernel, and the comparison that sets two such timings against each other.

A `TunedComparison` is admitted only when both sides searched under one workload's budget, each timed at least one
trial, and neither overspent its trial or wall-clock limit. An upstream tuner is held to the same budget: its time and
trials go into the same `TuningCost`. A default-settings startup is a `Comparison` under `Control.DEFAULTS`, which times
each side as shipped and reports startup, not compiler quality.
"""

import math
from enum import StrEnum, auto
from functools import cached_property

from krn._internals.dataclass import value

from .lanes import Candidate
from .workload import TuningBudget, Workload


class CacheWarmth(StrEnum):
    """Whether a search started from cached schedules or compiled artifacts."""

    COLD = auto()
    WARM = auto()


@value
class TuningCost:
    """What a search spent, by phase, and the candidates it timed.

    generation_seconds: proposing candidates.
    compilation_seconds: compiling candidates to artifacts.
    validation_seconds: checking candidates against their acceptance cases.
    timing_seconds: timed trials and finalist confirmation.
    model_seconds: overhead of a ranking or cost model; zero when the search uses none.
    trials: candidates timed.
    cache: whether cached schedules or artifacts were reused.
    """

    generation_seconds: float
    compilation_seconds: float
    validation_seconds: float
    timing_seconds: float
    model_seconds: float
    trials: int
    cache: CacheWarmth

    def __post_init__(self) -> None:
        phases = (
            ("generation_seconds", self.generation_seconds),
            ("compilation_seconds", self.compilation_seconds),
            ("validation_seconds", self.validation_seconds),
            ("timing_seconds", self.timing_seconds),
            ("model_seconds", self.model_seconds),
        )
        for field, seconds in phases:
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"TuningCost.{field} must be finite and >= 0, got {seconds}")
        if self.trials < 0:
            raise ValueError(f"TuningCost.trials must be >= 0, got {self.trials}")

    @cached_property
    def total_seconds(self) -> float:
        """Every charged phase together, which the budget's deadline bounds."""
        return (
            self.generation_seconds
            + self.compilation_seconds
            + self.validation_seconds
            + self.timing_seconds
            + self.model_seconds
        )


@value
class TuningRun:
    """One side of a tuned comparison: the candidate a search selected and the cost it spent selecting it."""

    candidate: Candidate
    cost: TuningCost


@value
class TunedComparison:
    """Two tuned candidates searched under one workload's budget, admitted only when both spent it fairly.

    workload: the contract both searches ran under; it must carry a tuning budget.
    candidate: the side the comparison is about.
    baseline: the side it is measured against.
    """

    workload: Workload
    candidate: TuningRun
    baseline: TuningRun

    def __post_init__(self) -> None:
        budget = self.workload.tuning
        if budget is None:
            raise ValueError(
                f"TunedComparison needs a Workload with a tuning budget, {self.workload.name!r} has none; "
                "compare default settings under Control.DEFAULTS"
            )
        self._within(self.candidate, budget)
        self._within(self.baseline, budget)

    @staticmethod
    def _within(run: TuningRun, budget: TuningBudget) -> None:
        name, cost = run.candidate.name, run.cost
        if cost.trials == 0:
            raise ValueError(f"{name!r} timed no trials, so it did not tune; compare it under Control.DEFAULTS")
        if cost.trials > budget.trials:
            raise ValueError(f"{name!r} timed {cost.trials} trials, over the budget of {budget.trials}")
        if cost.total_seconds > budget.seconds:
            raise ValueError(f"{name!r} spent {cost.total_seconds}s, over the budget of {budget.seconds}s")
