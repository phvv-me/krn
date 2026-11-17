"""The random baseline: the admitted pool in one seeded shuffle."""

import random
from collections.abc import Iterator, Sequence

from krn.compiler.schedule import Candidate

from .incumbent import Incumbent
from .strategy import Strategy


class RandomSample(Strategy):
    """The admitted pool in one shuffle drawn from the search's seed. It reads the incumbent for nothing."""

    def proposals(self, pool: Sequence[Candidate], incumbent: Incumbent, rng: random.Random) -> Iterator[Candidate]:
        order = list(pool)
        rng.shuffle(order)
        yield from order
