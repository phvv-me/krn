from collections.abc import Callable

from .._internals.dataclass import value
from .benchmark import BenchSample, benchmark, noop, timed


@value
class Latency:
    """How long one call takes on a device that is busy and on one that has rested.

    hot: the calls timed back to back.
    cold: each call timed after the device sat idle for the gap.
    """

    hot: BenchSample
    cold: BenchSample

    @property
    def idle_penalty(self) -> float:
        """The median cold time over the median hot time: above 1, the device slows down when it rests."""
        return self.cold.median_us / self.hot.median_us


def latency[T, S](
    fn: Callable[[], T], *, sync: Callable[[], S] | None = None, gap: float = 0.02, iters: int = 20
) -> Latency:
    """Time zero-arg `fn` back to back and after an idle gap.

    A device that rests runs its next kernel slower: on the Apple M4 Pro GPU a kernel of 0.7 ms took 3.0 ms of device
    time after 20 ms of idle (2026-11-14). A single timing of a short kernel says little until it names which of the
    two it measured.

    sync: the barrier of `benchmark`.
    gap: seconds the device is left idle before each cold run.
    """
    if gap <= 0:
        raise ValueError("latency requires a positive gap; benchmark times the calls back to back")
    hot = benchmark(fn, label="hot", iters=iters, sync=sync)
    return Latency(hot=hot, cold=BenchSample(label="cold", samples=timed(fn, sync or noop, iters, gap)))
