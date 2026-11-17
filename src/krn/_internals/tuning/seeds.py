"""The starting schedules of a search: the safe schedule, the caller's exact cached winners, then related-workload
hints.

The safe schedule is the one every target admits, so a search that finds nothing better still returns a launchable
kernel. Winners and hints are admitted on this target before they are tried, and an illegal one is dropped. Exact
winners arrive keyed by the caller's identity; this module never reads a cache itself.
"""

from krn._internals.dataclass import value
from krn.compiler.schedule import Candidate, Space
from krn.errors import TargetError
from krn.facts.targets import Target


def safe(space: Space, target: Target) -> Candidate:
    """The smallest tile, threads, vector and stage count the space admits on `target`, unrolled not at all."""
    return Candidate(
        tile=(min(space.tiles),) * len(space.axes),
        order=space.axes,
        vector=min(space.vector_domain(target).values),
        threads=min(space.thread_domain(target).values),
        unroll=1,
        stages=min(space.stage_domain(target).values),
    )


@value
class Seeds:
    """The schedules a search starts from, in the order they are tried, each once. The safe schedule comes first and is
    never dropped; a winner or hint the space refuses on this target is dropped."""

    space: Space
    target: Target
    winners: tuple[Candidate, ...] = ()
    hints: tuple[Candidate, ...] = ()

    def ordered(self) -> list[Candidate]:
        first = safe(self.space, self.target)
        self.space.admit(first, self.target)
        seeds = dict.fromkeys([first, *self.winners, *self.hints])
        return [each for each in seeds if each == first or self._admitted(each)]

    def _admitted(self, candidate: Candidate) -> bool:
        try:
            self.space.admit(candidate, self.target)
        except TargetError, ValueError:
            return False
        return True
