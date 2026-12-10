import time
from collections.abc import Callable, Mapping
from statistics import fmean, median

from .._internals.dataclass import value
from ._constants import MICROSECONDS_PER_SECOND, STEADY_CALLS
from ._logging import logger


@value
class BenchSample:
    """Timing of one callable."""

    label: str
    samples: tuple[float, ...]

    @property
    def mean_us(self) -> float:
        return fmean(self.samples)

    @property
    def median_us(self) -> float:
        return median(self.samples)

    @property
    def min_us(self) -> float:
        return min(self.samples)

    @property
    def runs(self) -> int:
        return len(self.samples)


def noop() -> None:
    pass


def timed[T, S](fn: Callable[[], T], barrier: Callable[[], S | None], iters: int, gap: float) -> tuple[float, ...]:
    """The microseconds of `iters` runs of `fn` with its barrier, each after `gap` seconds of idle."""
    samples: list[float] = []
    for _ in range(iters):
        time.sleep(gap)
        start = time.perf_counter()
        fn()
        barrier()
        samples.append((time.perf_counter() - start) * MICROSECONDS_PER_SECOND)
    return tuple(samples)


def benchmark[T, S](
    fn: Callable[[], T],
    *,
    label: str = "fn",
    iters: int = 20,
    warmup: int = 3,
    sync: Callable[[], S] | None = None,
) -> BenchSample:
    """Time zero-arg `fn` over `iters` runs after `warmup` untimed calls."""
    if iters < 1 or warmup < 0:
        raise ValueError("benchmark requires iters >= 1 and warmup >= 0")
    barrier: Callable[[], S | None] = sync or noop
    for _ in range(warmup):
        fn()
    barrier()
    return BenchSample(label=label, samples=timed(fn, barrier, iters, 0.0))


def steady[T, S](
    fn: Callable[[], T],
    *,
    label: str = "fn",
    calls: int = STEADY_CALLS,
    batches: int = 5,
    sync: Callable[[], S] | None = None,
) -> BenchSample:
    """Time zero-arg `fn` as a warmed machine repeats it, the steady series kbench ranks.

    Each sample is one batch of `calls` back-to-back calls closed by one barrier, over `calls`, and `min_us` is the
    best batch."""
    if calls < 1 or batches < 1:
        raise ValueError("steady requires calls >= 1 and batches >= 1")
    barrier: Callable[[], S | None] = sync or noop
    fn()
    barrier()
    samples = []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        barrier()
        samples.append((time.perf_counter() - start) * MICROSECONDS_PER_SECOND / calls)
    return BenchSample(label=label, samples=tuple(samples))


def compare[T, S](
    cases: Mapping[str, Callable[[], T]],
    *,
    iters: int = 20,
    warmup: int = 3,
    sync: Callable[[], S] | None = None,
) -> list[BenchSample]:
    """Benchmark each named callable and print a mean/min-time table, fastest first."""
    samples = sorted(
        (benchmark(fn, label=name, iters=iters, warmup=warmup, sync=sync) for name, fn in cases.items()),
        key=lambda s: s.mean_us,
    )
    width = max((len(s.label) for s in samples), default=4)
    for sample in samples:
        logger.info(f"{sample.label:{width}s}  {sample.mean_us:10.3f} us  (min {sample.min_us:.3f})")
    return samples
