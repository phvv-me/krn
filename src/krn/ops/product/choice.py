from collections.abc import Mapping, Sequence

from ..._internals.dataclass import node
from ..candidates import Candidate, Op


@node
class Choice:
    """What accepts a problem, worked out once.

    `pool` is the candidates that take it in the order a call tries them, and `plans` in the order a plan does
    (`Dispatcher._ruled`)."""

    candidates: Mapping[Op, Sequence[Candidate]]
    order: tuple[str, ...]
    pool: tuple[Candidate, ...]
    plans: tuple[Candidate, ...]
    policy: str
    plan_policy: str

    def ranking(self, *, planned: bool) -> tuple[tuple[Candidate, ...], str]:
        """Reuse the ranking that selected the call or prepared plan."""
        return (self.plans, self.plan_policy) if planned else (self.pool, self.policy)
