"""One bounded search: measure the seeds, then the strategy's proposals, each spending one trial of the shared
budget."""

import random
from collections.abc import Callable, Iterator
from itertools import chain

from krn._internals.dataclass import value
from krn._internals.tuning.budget import BudgetExhausted, TrialBudget
from krn._internals.tuning.seeds import Seeds, safe
from krn.compiler.schedule import Candidate
from krn.errors import TargetError

from .incumbent import Incumbent
from .strategy import Strategy

Measure = Callable[[Candidate], float]


@value
class Search:
    """A seeded strategy over the space of `seeds`, returning the fastest measured schedule. `measure` times one
    candidate in seconds. The seeds are measured first, starting with the safe schedule, so the safe schedule stands
    unless a measured one is faster."""

    strategy: Strategy
    seed: int = 0

    def run(self, seeds: Seeds, budget: TrialBudget, measure: Measure) -> Incumbent:
        rng = random.Random(self.seed)
        pool = list(seeds.space.candidates(seeds.target))
        incumbent = Incumbent(candidate=safe(seeds.space, seeds.target))
        proposals = chain(seeds.ordered(), self.strategy.proposals(pool, incumbent, rng))
        for candidate in _spending(proposals, seeds, budget):
            incumbent.offer(candidate, measure(candidate))
        return incumbent


def _spending(proposals: Iterator[Candidate], seeds: Seeds, budget: TrialBudget) -> Iterator[Candidate]:
    """The proposals the space admits, each once, each spending one trial, until the budget is spent. A refused proposal
    spends nothing and is skipped."""
    seen: set[Candidate] = set()
    for candidate in proposals:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            budget.propose(seeds.space, seeds.target, candidate)
        except TargetError:
            continue
        except BudgetExhausted:
            return
        yield candidate
