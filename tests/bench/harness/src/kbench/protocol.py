"""The timing protocol every device and language is measured under, in fixed counts, the same for every version.

A warmup runs `warm_calls` calls back to back, and on for at least `warm_seconds`, so a short call still brings the
device's clocks up. The steady series follows, the runtime of a warmed machine repeating work: `batches` batches of
back-to-back calls with one synchronize at each end, each sample a batch's time over its calls. Then `settle_calls`
calls settle the latency series in the cycle of its samples, cooled and flushed, and that series, the isolated call,
takes `singles` samples, each after a flush of the caches. Each series runs with Python's collector paused. No series
stops on its own spread: a noisy version keeps its noise, and the statistics downstream widen their intervals for it.

Two bounds are the protocol's too, and the bench plugin enforces them: a version's first call, with its compile (a child
process's build, start and first call), gets `compile_seconds`, and the timed series together get `run_seconds`, which a
series whose first warm call shows it cannot fit (`Unfinishable`) gives up at once; the rest of the body, its inputs
placed and its output checked, has the item's timeout. Every count is a field of one value,
loadable from TOML. Every callee is timed on one clock, the host clock around synchronizes, so no language is ranked on
a device counter that another lacks."""

import gc
import math
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import field, replace
from enum import StrEnum, auto
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from ._values import value

if TYPE_CHECKING:
    from .callee import Callee, Metered

_NS = 1e9
_MAD_TO_SIGMA = 1.4826  # the consistency constant of the median absolute deviation for a normal spread
_RHO_CAP = 0.95  # the largest lag-1 autocorrelation a series is credited with, so one never counts as a single sample
# How far past `run_seconds` one warm call times the series' least calls must reach before the series ends at once: the
# rest of its calls would have to run this many times faster than the first warm one to fit. On the GH200 a Grace
# matmul of 10000 cubed takes 24 s a call, so its series met the 180 s bound after three minutes, 15 times in one shard
_PROJECTED = 2.0


class Unfinishable(Exception):
    """A series that cannot end inside `run_seconds`: its first warm call, the one after the compiling call, times the
    calls the protocol makes at the least passes the bound `_PROJECTED` times over. The row is the `timeout` the bound
    would have given, without the bound's wait.

    reason: the projection, for the row's error."""

    def __init__(self, call_ns: int, calls: int) -> None:
        self.reason = f"projected from a warm call of {call_ns / _NS:.3g} s and the {calls} calls of its series"
        super().__init__(self.reason)


class Flush(StrEnum):
    """What the flush before each sample did to the caches, recorded beside every series it shaped. A fill displaces
    cache lines but is never claimed to make the next call cold."""

    MEMSET = auto()  # a memset of max(256 MiB, 4 x L2) on CUDA
    FILL = auto()  # a fill of a 512 MiB private buffer on Metal
    READ = auto()  # a read of a 256 MiB array on the CPU
    NONE = auto()  # a callee that flushes nothing


@value
class Conditions:
    """What the device was doing around one measurement. Each field records what the device showed, and none is a
    demand on it.

    thermal_ok: False when the device stayed below its resume headroom for the whole pause limit, so samples ran hot.
    paused_s: the seconds the guard held samples back.
    sm_mhz_median: the median SM clock read just after each timed call; None where the device gives no clock.
    temperature_c_median: the median temperature read just after each timed call; None where none is read.
    power_limit_w_median: the median power limit read after each timed call (the power draw needs a sampling window,
        so it is not recorded per sample); None where the device gives no limit.
    throttle_reasons: the NVML clock event reasons seen after the timed calls, sorted; None where none are read.
    persistence_mode: whether the NVIDIA driver keeps the card initialized between processes; None where it has no mode.
    low_power_mode: whether macOS Low Power Mode is on; None where the host does not say.
    """

    thermal_ok: bool = True
    paused_s: float = 0.0
    sm_mhz_median: float | None = None
    temperature_c_median: float | None = None
    power_limit_w_median: float | None = None
    throttle_reasons: tuple[str, ...] | None = None
    persistence_mode: bool | None = None
    low_power_mode: bool | None = None


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    """The value `fraction` of the way through sorted samples, interpolated between the two nearest."""
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _median(values: Sequence[float]) -> float:
    return _percentile(sorted(values), 0.5)


@value
class Stats:
    """One timed series in nanoseconds, with the statistics the protocol reads from it.

    samples: the raw series in run order.
    median_ns, rcv, p10_ns, p90_ns, min_ns: the median, the robust spread, the 10th and 90th percentiles, the minimum.
    effective_n: the samples' effective count, which their lag-1 autocorrelation lowers.
    drift: the median of the second half over the median of the first, so a run that slows or speeds up shows here.
    stable: the spread and the drift were within the protocol's bounds; the protocol that timed the series sets it.
    """

    samples: tuple[int, ...]
    stable: bool = False

    def __post_init__(self) -> None:
        if len(self.samples) < 2:
            raise ValueError("a series needs two samples for a spread and a drift")

    @cached_property
    def median_ns(self) -> float:
        return _median(self.samples)

    @cached_property
    def rcv(self) -> float:
        """The robust relative spread, 1.4826 * MAD / median, which a few outliers cannot move."""
        centre = self.median_ns
        return _MAD_TO_SIGMA * _median([abs(value - centre) for value in self.samples]) / centre

    @cached_property
    def effective_n(self) -> float:
        """The effective sample count of a series whose neighbors correlate, n (1 - rho) / (1 + rho).

        rho is the lag-1 autocorrelation, held in [0, 0.95]: a series that drifts in runs counts fewer independent
        samples, and one that alternates counts no more than it has. Over the r6 rows of an RTX 4090 the median rho was
        0.13 and the 90th percentile 0.52, a third of the samples effective (2026-11-23)."""
        mean = sum(self.samples) / self.n
        deviations = [value - mean for value in self.samples]
        spread = sum(deviation * deviation for deviation in deviations)
        rho = min(max(sum(a * b for a, b in pairwise(deviations)) / spread if spread else 0.0, 0.0), _RHO_CAP)
        return self.n * (1 - rho) / (1 + rho)

    @cached_property
    def p10_ns(self) -> float:
        return _percentile(sorted(self.samples), 0.1)

    @cached_property
    def p90_ns(self) -> float:
        return _percentile(sorted(self.samples), 0.9)

    @cached_property
    def drift(self) -> float:
        half = self.n // 2
        return _median(self.samples[half:]) / _median(self.samples[:half])

    @property
    def min_ns(self) -> int:
        return min(self.samples)

    @property
    def n(self) -> int:
        return len(self.samples)


@value
class Warmup:
    """How a warmup ended: its call count and the median of its last `warm_calls` calls, which ran back to back with no
    flush between them."""

    calls: int
    median_ns: float


@value
class Measurement:
    """One protocol run on one callee: how its samples were flushed, how its warmup ended, its host series and the
    conditions the device ran in.

    warm_ns: the median of the warmup's last `warm_calls` calls, the time of a call back to back with the one before.
    warm_metered, metered: what the device's counters read over the warmup and over the timed series, None where the
        device has none.
    steady, batch_calls: the steady series, each sample a batch's host time over its calls, and the calls a batch
        made; None for a callee that cannot batch, a child process that times itself.
    """

    flush: Flush
    warm_calls: int
    warm_ns: float
    host: Stats
    steady: Stats | None = None
    batch_calls: int | None = None
    conditions: Conditions = field(default_factory=Conditions)
    warm_metered: Metered | None = None
    metered: Metered | None = None


@value
class Protocol:
    """The counts and bounds of one protocol run, the same for every version, every one a field so a TOML file can set
    it.

    warm_calls, warm_seconds: the warmup's calls back to back and its floor of time; it runs whichever ends later.
    settle_calls: the calls that settle a series after the warmup, each cooled and flushed as a sample is.
    batches, batch_seconds, batch_calls: the steady series' batches, each with the calls, doubled from one, that make
        a batch last about `batch_seconds`, and the cap of calls a batch makes.
    singles: the isolated calls of the latency series, each cooled and flushed first.
    stable_rcv, drift_low, drift_high: the bounds of a stable series, its spread and its drift.
    compile_seconds: the bound on a version's first call with its compile (a child process's build and start).
    run_seconds: the bound on the timed series together, the warmup to the last isolated call.
    """

    warm_calls: int = 25
    warm_seconds: float = 0.25
    settle_calls: int = 20
    batches: int = 50
    batch_seconds: float = 0.001
    batch_calls: int = 1000
    singles: int = 30
    stable_rcv: float = 0.05
    drift_low: float = 0.97
    drift_high: float = 1.03
    compile_seconds: float = 10.0
    run_seconds: float = 3.0

    def __post_init__(self) -> None:
        if min(self.warm_calls, self.batches, self.singles) < 2 or self.settle_calls < 1 or self.batch_calls < 1:
            raise ValueError("each series needs two samples for a spread and a drift, and a batch makes a call")
        if min(self.warm_seconds, self.batch_seconds, self.compile_seconds, self.run_seconds) <= 0:
            raise ValueError("the times and bounds must be positive")
        if not self.drift_low < self.drift_high:
            raise ValueError("drift_low must be below drift_high")

    @classmethod
    def from_toml(cls, path: Path, *, table: str = "protocol") -> Protocol:
        """The protocol that `[table]` of a TOML file sets.

        Each key names a field, so an unknown key is refused."""
        with path.open("rb") as file:
            return cls(**tomllib.load(file)[table])

    def measure[Out](self, callee: Callee[Out]) -> Measurement:
        """Warm the callee, time its steady series, then settle it and time its isolated calls.

        Every series is on the host clock, which every language and device shares."""
        warm, warm_metered = callee.meter(lambda: self._warm(callee))
        steady = self._paused(lambda: self._steady(callee))
        self._settle(callee)
        host, metered = callee.meter(lambda: self._paused(lambda: self._single(callee)))
        measured = replace(self._measurement(callee, warm, host), warm_metered=warm_metered, metered=metered)
        return measured if steady is None else replace(measured, steady=steady[0], batch_calls=steady[1])

    def _measurement[Out](self, callee: Callee[Out], warm: Warmup, host: Stats) -> Measurement:
        return Measurement(
            flush=callee.flush_kind,
            warm_calls=warm.calls,
            warm_ns=warm.median_ns,
            host=host,
            conditions=callee.conditions(),
        )

    @property
    def least_calls(self) -> int:
        """The calls a series makes at the least: the warmup's, one a steady batch, the settling and isolated ones."""
        return self.warm_calls + self.batches + self.settle_calls + self.singles

    def _warm[Out](self, callee: Callee[Out]) -> Warmup:
        """Call back to back `warm_calls` times, and on until `warm_seconds` have passed. Raise `Unfinishable` when the
        first call shows the series cannot fit `run_seconds`."""
        began = time.perf_counter_ns()
        first = callee.call(device=False).host_ns
        if first * self.least_calls > _PROJECTED * self.run_seconds * _NS:
            raise Unfinishable(first, self.least_calls)
        times = [first]
        while len(times) < self.warm_calls or time.perf_counter_ns() - began < self.warm_seconds * _NS:
            times.append(callee.call(device=False).host_ns)
        return Warmup(calls=len(times), median_ns=_median(times[-self.warm_calls :]))

    def _settle[Out](self, callee: Callee[Out]) -> None:
        """Run `settle_calls` calls in the cycle of the samples, each cooled and flushed.

        Calls that wait in a sync between samples settle after back-to-back calls have, and a series that settled
        while timed drifted."""
        for _ in range(self.settle_calls):
            callee.cool()
            callee.flush()
            callee.call(device=False)

    def _paused[T](self, series: Callable[[], T]) -> T:
        """A timed series with Python's collector paused, as it is for every callee.

        So no sample takes a collection another version's sample does not. A collector that was off stays off."""
        collecting = gc.isenabled()
        gc.disable()
        try:
            return series()
        finally:
            if collecting:
                gc.enable()

    def _single[Out](self, callee: Callee[Out]) -> Stats:
        """`singles` isolated calls, each timed on the host clock.

        Each is cooled first, then the caches are flushed."""
        times: list[int] = []
        for _ in range(self.singles):
            callee.cool()
            callee.flush()
            times.append(callee.call(device=False).host_ns)
            callee.observe()
        return self._stats(times)

    def _batch_calls[Out](self, callee: Callee[Out]) -> int | None:
        """The calls a batch makes, at most `batch_calls`.

        They double from one until a batch lasts `batch_seconds`. A batch is sized by its own time, its two synchronizes
        in it, not by the warm call's: a warm call waits in a synchronize of its own, about 100 us on the Apple GPU
        against a few for a launch, so batches sized from it made 8 launches and timed the synchronize. None for a
        callee that cannot batch."""
        calls = 1
        while (
            (took := callee.batch(calls)) is not None and took < self.batch_seconds * _NS and calls < self.batch_calls
        ):
            calls = min(self.batch_calls, 2 * calls)
        return None if took is None else calls

    def _steady[Out](self, callee: Callee[Out]) -> tuple[Stats, int] | None:
        """`batches` batches of back-to-back calls, one synchronize at each end.

        A batch makes enough calls to last about `batch_seconds`, so a short call's launch overlaps the device's work
        as a loop that repeats it does. None for a callee that cannot batch."""
        if (calls := self._batch_calls(callee)) is None:
            return None
        times: list[int] = []
        for _ in range(self.batches):
            if (took := callee.batch(calls)) is None:
                return None
            times.append(round(took / calls))
        return self._stats(times), calls

    def _stats(self, times: Sequence[int]) -> Stats:
        stats = Stats(samples=tuple(times))
        stable = stats.rcv <= self.stable_rcv and self.drift_low <= stats.drift <= self.drift_high
        return replace(stats, stable=stable)
