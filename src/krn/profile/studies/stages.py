from collections.abc import Callable, Mapping

from krn._internals.dataclass import value

from ...hw.devices.base import Adapter
from ...runtime.api import Device
from .._logging import logger
from ..benchmark import BenchSample, benchmark
from ..enums import Activity
from ..profiler import Profiler
from ..result import Profile
from ..spans import span

_US_PER_MS = 1e3


@value
class StageProfile:
    """Result of `profile_stages`: wall-clock per stage and an optional deep trace."""

    samples: tuple[BenchSample, ...] = ()
    profile: Profile | None = None

    def __str__(self) -> str:
        if self.profile is None:
            return self.timing_text()
        return f"{self.timing_text()}\n\n{self.profile.report()}\n\n{self.profile.trace_report()}"

    def show(self) -> None:
        logger.info(str(self))

    def timing_text(self) -> str:
        """The plain-text per-stage mean/min table, without the deep trace."""
        if not self.samples:
            return "No stages profiled."
        header = f"{'stage':<24}{'mean':>13}{'min':>16}"
        rows = [
            f"{s.label:<24}{s.mean_us / _US_PER_MS:>10.3f} ms{s.min_us / _US_PER_MS:>10.3f} ms (min)"
            for s in self.samples
        ]
        return "\n".join([header, *rows])


def profile_stages[T](
    cases: Mapping[str, Callable[[], T]],
    *,
    device: Device | None = None,
    gpu: Adapter | None = None,
    sync: Callable[[], None] | None = None,
    trace: bool | Activity = False,
    iters: int = 5,
    warmup: int = 1,
) -> StageProfile:
    """Time each stage with a GPU barrier and optionally collect native activity separately."""
    if gpu is None:
        if device is None:
            device = Device.current()
        if sync is None:
            sync = device.sync
    elif device is not None:
        raise ValueError("choose a device or a gpu adapter")
    samples = tuple(benchmark(fn, label=name, iters=iters, warmup=warmup, sync=sync) for name, fn in cases.items())
    if not trace:
        return StageProfile(samples=samples)
    activities = Activity.KERNEL if device is not None else Activity.ALL
    with Profiler(
        device,
        gpus=(gpu,) if gpu is not None else (),
        features=Profiler.Feature.SPANS | Profiler.Feature.ACTIVITY,
        activities=trace if isinstance(trace, Activity) else activities,
    ) as profiler:
        for name, fn in cases.items():
            with span(name):
                fn()
                if sync is not None:
                    sync()
    return StageProfile(samples=samples, profile=profiler.result())
