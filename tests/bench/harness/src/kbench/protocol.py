"""Measure warm throughput and isolated latency separately on a synchronized host clock."""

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
_MAD_TO_SIGMA = 1.4826
_RHO_CAP = 0.95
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

    MEMSET = auto()
    FILL = auto()
    READ = auto()
    NONE = auto()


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
    samples_ns: tuple[int, ...]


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
    warm_samples_ns: tuple[int, ...]
    host: Stats
    steady: Stats | None = None
    batch_calls: int | None = None
    batch_ns: tuple[int, ...] | None = None
    conditions: Conditions = field(default_factory=Conditions)
    warm_metered: Metered | None = None
    steady_metered: Metered | None = None
    post_batch_metered: Metered | None = None
    post_batch: Stats | None = None
    metered: Metered | None = None


@value
class Protocol:
    """The counts and bounds of one protocol run, the same for every version, every one a field so a TOML file can set
    it.

    warm_calls, warm_seconds: the warmup's calls back to back and its floor of time; it runs whichever ends later.
    settle_calls: the calls that settle a series after the warmup, each cooled and flushed as a sample is.
    batches, batch_seconds, batch_calls: the steady series' batches, each with the calls, doubled from one, that make
        a batch last about `batch_seconds`, in which an Apple GPU raises its clock, and the cap of calls it makes.
    singles: the isolated calls of the latency series, each cooled and flushed first.
    stable_rcv, drift_low, drift_high: the bounds of a stable series, its spread and its drift.
    compile_seconds: the bound on a version's first call with its compile (a child process's build and start).
    run_seconds: the bound on the timed series together, the warmup to the last isolated call.
    """

    warm_calls: int = 25
    warm_seconds: float = 0.25
    settle_calls: int = 20
    batches: int = 12
    batch_seconds: float = 0.020
    batch_calls: int = 16384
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
        warm, warm_metered = callee.meter(lambda: self.warmup(lambda: callee.call(device=False).host_ns))
        steady, steady_metered = callee.meter(lambda: self.steady(callee.batch))
        post = post_metered = None
        if steady is not None:
            post, post_metered = callee.meter(
                lambda: self._stats([callee.call(device=False).host_ns for _ in range(self.warm_calls)])
            )
        self._settle(callee)
        host, metered = callee.meter(lambda: self._paused(lambda: self._single(callee)))
        measured = replace(self._measurement(callee, warm, host), warm_metered=warm_metered, metered=metered)
        return (
            measured
            if steady is None
            else replace(
                measured,
                steady=steady[0],
                batch_calls=steady[1],
                batch_ns=steady[2],
                steady_metered=steady_metered,
                post_batch=post,
                post_batch_metered=post_metered,
            )
        )

    def _measurement[Out](self, callee: Callee[Out], warm: Warmup, host: Stats) -> Measurement:
        return Measurement(
            flush=callee.flush_kind,
            warm_calls=warm.calls,
            warm_ns=warm.median_ns,
            warm_samples_ns=warm.samples_ns,
            host=host,
            conditions=callee.conditions(),
        )

    @property
    def least_calls(self) -> int:
        """The fewest calls a series makes.

        They are the warmup's, one steady batch, and the settling and isolated ones."""
        return self.warm_calls + self.batches + self.settle_calls + self.singles

    def warmup(self, single: Callable[[], int]) -> Warmup:
        """Call back to back `warm_calls` times, and on until `warm_seconds` have passed.

        Raise `Unfinishable` when the first call shows the series cannot fit `run_seconds`."""
        began = time.perf_counter_ns()
        first = single()
        if first * self.least_calls > _PROJECTED * self.run_seconds * _NS:
            raise Unfinishable(first, self.least_calls)
        times = [first]
        while len(times) < self.warm_calls or time.perf_counter_ns() - began < self.warm_seconds * _NS:
            times.append(single())
        samples = tuple(times[-self.warm_calls :])
        return Warmup(calls=len(times), median_ns=_median(samples), samples_ns=samples)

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

    def _batch_calls(self, batch: Callable[[int], int | None]) -> int | None:
        """Calibrate a fixed count with synchronized pilot batches. Record only complete batches."""
        calls = 1
        target = self.batch_seconds * _NS
        while (elapsed := batch(calls)) is not None:
            if calls == self.batch_calls or elapsed >= target:
                return calls
            calls = min(self.batch_calls, calls * 2, max(calls + 1, math.ceil(calls * target / max(1, elapsed))))
        return None

    def steady(self, batch: Callable[[int], int | None]) -> tuple[Stats, int, tuple[int, ...]] | None:
        """Measure completed calls with the same calibration for diagnostics and leaderboard runs."""
        return self._paused(lambda: self._steady(batch))

    def _steady(self, batch: Callable[[int], int | None]) -> tuple[Stats, int, tuple[int, ...]] | None:
        """Keep raw durations so throughput can be recomputed without rounding."""
        if (calls := self._batch_calls(batch)) is None:
            return None
        elapsed: list[int] = []
        for _ in range(self.batches):
            if (took := batch(calls)) is None:
                return None
            elapsed.append(took)
        return self._stats([round(t / calls) for t in elapsed]), calls, tuple(elapsed)

    def _stats(self, times: Sequence[int]) -> Stats:
        stats = Stats(samples=tuple(times))
        stable = stats.rcv <= self.stable_rcv and self.drift_low <= stats.drift <= self.drift_high
        return replace(stats, stable=stable)
