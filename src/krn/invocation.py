"""Link one scheduling decision to its launches."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from itertools import count
from secrets import randbits

from .structure import Decision

identities = count(randbits(48))


@dataclass(frozen=True, kw_only=True)
class Invocation:
    """One execution of a scheduling decision, including all its launches."""

    decision: Decision
    id: int = field(default_factory=lambda: next(identities), init=False)
    ancestors: tuple[int, ...] = ()
    parent: Invocation | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.parent is not None:
            if self.ancestors and self.ancestors != self.parent.path:
                raise ValueError("invocation ancestors must match the parent path")
            object.__setattr__(self, "ancestors", self.parent.path)

    def lineage(self) -> Iterator[Invocation]:
        """Walk from the direct owner to the outermost recorded decision."""
        current: Invocation | None = self
        while current is not None:
            yield current
            current = current.parent

    @property
    def path(self) -> tuple[int, ...]:
        return (*self.ancestors, self.id)

    @cached_property
    def schedule_id(self) -> str:
        return self.decision.schedule_id


def invocation_key(invocation: Invocation | int) -> int:
    """A live invocation or the ID from a saved profile."""
    if isinstance(invocation, Invocation):
        return invocation.id
    if type(invocation) is not int or invocation < 0:
        raise ValueError("expected an invocation or nonnegative invocation ID")
    return invocation
