"""What a count of mismatches over repeated runs establishes, and under which sampling model."""

from math import log, sqrt

from krn._internals.dataclass import value
from krn._internals.sensitivity.evidence import Evidence


@value
class MismatchEstimate:
    """A mismatch count over `samples` runs, with the sampling model its bound assumes.

    model says how the runs were drawn, in words, such as "iid fresh-process repeats". The bound holds only under that
    model, so a study that repeats runs inside one process states that model rather than borrowing this one.
    Zero observed mismatches is no proof of identity: the bound stays above zero.
    """

    model: str
    observed: int
    samples: int
    evidence: Evidence

    def __post_init__(self) -> None:
        if self.samples < 1 or not 0 <= self.observed <= self.samples:
            raise ValueError("a mismatch estimate needs at least one sample and 0 <= observed <= samples")

    @property
    def frequency(self) -> float:
        """The observed fraction of runs that mismatched; refused for synthetic evidence, which has no frequency."""
        if self.evidence is Evidence.SYNTHETIC:
            raise ValueError("a synthetic alternate tree has no execution frequency; only observed runs do")
        return self.observed / self.samples

    def upper_bound(self, alpha: float = 0.05) -> float:
        """The one-sided Hoeffding bound on the mismatch probability at tail level `alpha`, under the stated model."""
        if not 0 < alpha < 1:
            raise ValueError("the tail level must lie strictly between zero and one")
        return min(1.0, self.frequency + sqrt(log(1.0 / alpha) / (2 * self.samples)))
