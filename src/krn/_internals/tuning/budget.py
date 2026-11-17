"""The trial budget every upstream tuner shares. A proposal is a typed `Candidate`, checked against its target before it
spends anything, and all tuners that share one budget draw on one count, so no searcher runs past the trials the others
left.
"""

import threading

from krn.compiler.schedule import Candidate, Space
from krn.facts.targets import Target


class BudgetExhausted(RuntimeError):
    """Every trial of the budget is spent, so the proposal is refused and no tuner may spend past the limit."""


class TrialBudget:
    """At most `trials` admitted proposals across every tuner that shares this budget. The limit check and the count run
    under one lock, so concurrent tuners never spend the same trial."""

    def __init__(self, *, trials: int) -> None:
        if trials < 1:
            raise ValueError(f"trials={trials}: a budget needs at least one trial")
        self._trials = trials
        self._spent = 0
        self._lock = threading.Lock()

    @property
    def remaining(self) -> int:
        return self._trials - self._spent

    def propose(self, space: Space, target: Target, candidate: Candidate) -> Candidate:
        """The candidate once `space` admits it on `target` and a trial is left, spending one trial. An illegal schedule
        raises the explained `TargetError` and spends nothing."""
        space.admit(candidate, target)
        with self._lock:
            if self._spent >= self._trials:
                raise BudgetExhausted(f"all {self._trials} trials are spent; no tuner may propose another schedule")
            self._spent += 1
        return candidate
