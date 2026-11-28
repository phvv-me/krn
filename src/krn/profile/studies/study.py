import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import field

from krn._internals.dataclass import value

from ...hw.devices.base import Adapter
from ..profiler import Collection, Profiler
from ..result import Profile


@value
class Point(ABC):
    """One input configuration a study visits."""

    @property
    @abstractmethod
    def label(self) -> str:
        """A short name identifying this point among the others."""


@value
class Row[P: Point]:
    """One point's conditions beside what was observed there."""

    label: str
    point: P
    profile: Profile
    seconds: float = 0.0

    @property
    def has_evidence(self) -> bool:
        """Whether this point captured evidence, independently of any scientific verdict."""
        return bool(
            self.profile.summaries
            or self.profile.windows
            or self.profile.kernels
            or self.profile.memcpys
            or self.profile.activities
        )


@value
class Study[P: Point]:
    """A collection policy and the points to apply it at."""

    collection: Collection = field(default_factory=Collection)
    points: tuple[P, ...] = ()
    gpus: Sequence[Adapter] = ()

    @classmethod
    def over(
        cls,
        points: Sequence[P],
        *,
        collection: Collection | None = None,
        gpus: Sequence[Adapter] = (),
    ) -> Study[P]:
        return cls(collection=collection or Collection(), points=tuple(points), gpus=gpus)

    def run(self, work: Callable[[P], None], *, warm: bool = True) -> tuple[Row[P], ...]:
        """Measure `work` at every point, returning one row each.

        warm: run the first point once, unmeasured, so what a target compiles or allocates on
        """
        rows = []
        if warm and self.points:
            work(self.points[0])
        for point in self.points:
            started = time.perf_counter()
            with Profiler.under(self.collection, gpus=self.gpus) as profiler:
                work(point)
            rows.append(
                Row(
                    label=point.label,
                    point=point,
                    profile=profiler.result(),
                    seconds=time.perf_counter() - started,
                )
            )
        return tuple(rows)
