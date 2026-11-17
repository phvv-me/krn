"""The fastest measured schedule of one search, which the strategies read to search around it."""

import math
from dataclasses import dataclass

from krn.compiler.schedule import Candidate


@dataclass(slots=True)
class Incumbent:
    """The schedule to beat, its measured seconds and the trials spent. It starts at the safe schedule, unmeasured, so a
    search that spends no trial returns the safe schedule."""

    candidate: Candidate
    seconds: float = math.inf
    trials: int = 0

    def offer(self, candidate: Candidate, seconds: float) -> None:
        """Count one measured trial, and make `candidate` the incumbent only when it is strictly faster."""
        self.trials += 1
        if seconds < self.seconds:
            self.candidate, self.seconds = candidate, seconds
