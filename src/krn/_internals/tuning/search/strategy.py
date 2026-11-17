"""The order in which a search proposes schedules from the admitted pool."""

import random
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence

from krn.compiler.schedule import Candidate

from .incumbent import Incumbent


class Strategy(ABC):
    """A proposal order over the admitted pool. `incumbent` is read at each step, so a strategy can search around the
    fastest schedule measured so far, and `rng` is the search's seeded generator, so one seed proposes one sequence."""

    @abstractmethod
    def proposals(self, pool: Sequence[Candidate], incumbent: Incumbent, rng: random.Random) -> Iterator[Candidate]: ...
