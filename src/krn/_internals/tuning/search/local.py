"""The local baseline: schedules one setting away from the incumbent, with a seeded share of draws from the pool."""

import random
from collections.abc import Iterator, Sequence
from dataclasses import fields

from krn._internals.dataclass import value
from krn.compiler.schedule import Candidate

from .incumbent import Incumbent
from .strategy import Strategy


@value
class Local(Strategy):
    """Schedules that differ from the incumbent in one setting, in a seeded order. With probability `explore` a proposal
    is drawn from the whole pool instead, so a local optimum does not end the search. It makes one proposal per admitted
    schedule, so the pool bounds it."""

    explore: float = 0.25

    def __post_init__(self) -> None:
        if not 0 <= self.explore <= 1:
            raise ValueError(f"explore={self.explore}: expected a fraction from 0 to 1")

    def proposals(self, pool: Sequence[Candidate], incumbent: Incumbent, rng: random.Random) -> Iterator[Candidate]:
        centre: Candidate | None = None
        near: list[Candidate] = []
        for _ in range(len(pool)):
            if incumbent.candidate != centre:
                centre = incumbent.candidate
                near = [each for each in pool if _differing(each, centre) == 1]
            if near and rng.random() >= self.explore:
                yield rng.choice(near)
            else:
                yield rng.choice(pool)


def _differing(first: Candidate, second: Candidate) -> int:
    """How many schedule settings the two candidates set differently."""
    return sum(getattr(first, each.name) != getattr(second, each.name) for each in fields(Candidate))
