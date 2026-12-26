import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from statistics import fmean, median

from .._internals.dataclass import value
from ._logging import logger
from .constants import MICROSECONDS_PER_SECOND, STEADY_CALLS


@value
class BenchSample:
    """Timing of one callable."""

    label: str
    samples: tuple[float, ...]
    submit_us: tuple[float, ...] = ()

    @property
    def drain_us(self) -> tuple[float, ...]:
        """Time per call inside the final barrier of each batch, in sample order."""
        if not self.submit_us:
            return ()
        return tuple(total - sent for total, sent in zip(self.samples, self.submit_us, strict=True))

    def phases(self) -> str:
        """Median wall times, with any backpressure included in submission."""
        if not self.submit_us:
            return ""
        return f"submit {median(self.submit_us):.2f} us, drain {median(self.drain_us):.2f} us"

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


def idle(count: int, gap: float) -> Iterator[None]:
    """Yield once per sample after giving the device a rest."""
    for _ in range(count):
        time.sleep(gap)
        yield


def timed[T, S](
    fn: Callable[[], T],
    sync: Callable[[], S] | None,
    label: str,
    batches: Iterable[int | None],
    calls: int = 1,
) -> BenchSample:
    """Sample both sides of each barrier without timing individual calls in a batch."""

    def repeat() -> None:
        for _ in range(calls):
            fn()

    batch = fn if calls == 1 else repeat
    samples, submitted = [], []
    scale = MICROSECONDS_PER_SECOND / calls
    for _ in batches:
        start = time.perf_counter()
        batch()
        sent = time.perf_counter()
        end = sent
        if sync is not None:
            sync()
            end = time.perf_counter()
            submitted.append((sent - start) * scale)
        samples.append((end - start) * scale)
    return BenchSample(label=label, samples=tuple(samples), submit_us=tuple(submitted))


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
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    return timed(fn, sync, label, idle(iters, 0.0))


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
    fn()
    if sync is not None:
        sync()
    return timed(fn, sync, label, range(batches), calls)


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
