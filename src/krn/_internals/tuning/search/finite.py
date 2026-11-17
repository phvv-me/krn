"""The finite baseline: every admitted schedule once, in the space's fixed order."""

import random
from collections.abc import Iterator, Sequence

from krn.compiler.schedule import Candidate

from .incumbent import Incumbent
from .strategy import Strategy


class Finite(Strategy):
    """Every admitted schedule once, in the space's fixed order. It reads neither the incumbent nor the seed."""

    def proposals(self, pool: Sequence[Candidate], incumbent: Incumbent, rng: random.Random) -> Iterator[Candidate]:
        yield from pool
