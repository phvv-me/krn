"""A call measured on its host and on its device: its steady time, its host time by module, and the device's own
records of the kernels it ran, each read in a pass of its own so that no collector times another."""

import cProfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import CodeType

from .._internals.dataclass import value
from ..hw.enums import DeviceKind
from ..runtime.api import Device
from .benchmark import BenchSample, steady
from .constants import MICROSECONDS_PER_SECOND, STEADY_CALLS
from .ladder import Ladder, ladder
from .profiler import Feature, Profiler
from .trace import KernelTrace

_PACKAGE = Path(__file__).resolve().parent.parent
_NANOSECONDS_PER_MICROSECOND = 1e3


@value
class Launched:
    """One kernel's part of a call's device work (`profile_call`): its name in the device's records, its launches a
    call and its device time a call."""

    name: str
    per_call: float
    us: float


@value
class Spend:
    """One module's part of a call's host time (`profile_call`).

    `where` is a krn module's path in the package, another package's module or a native function; `top` the function
    that spends the most of it; `us` its self time a call, scaled to the steady time, and `calls` its calls a call."""

    where: str
    top: str
    us: float
    calls: float


@dataclass(frozen=True, kw_only=True)
class CallProfile:
    """Per-call steady, Python and GPU measurements from separate passes."""

    steady: BenchSample
    spends: tuple[Spend, ...]
    kernels: tuple[Launched, ...]
    traced_us: float | None
    device_us: float | None
    ladder: Ladder | None = None
    stream_us: float | None = None
    activity_gap: str = ""

    def lines(self, top: int = 12) -> list[str]:
        """The steady time, the device's share with each kernel, then the `top` largest spends."""
        total = self.steady.min_us
        interval = f"stream {self.stream_us:.2f} us a call" if self.stream_us is not None else "no device timing"
        device = (
            interval
            if self.traced_us is None or self.device_us is None
            else f"device busy {self.device_us:.2f} of {self.traced_us:.2f} us a traced call "
            f"({self.device_us / self.traced_us:.0%}), {sum(k.per_call for k in self.kernels):.2f} kernels a call"
        )
        return [
            f"{self.steady.label}: {total:.2f} us a call, the best of {self.steady.runs} batches; {device}",
            *([self.activity_gap] if self.activity_gap else []),
            *(f"{k.per_call:8.2f} x {k.us:7.2f} us  {k.name}" for k in self.kernels),
            f"batch medians per call, total {self.steady.median_us:.2f} us, {self.steady.phases()}",
            *(["layers timed separately, medians per call", *self.ladder.lines()] if self.ladder else []),
            *(
                f"{s.us:8.2f} us {s.us / total:6.1%} {s.calls:7.1f} calls  {s.where}"
                + ("" if s.top == s.where else f" ({s.top})")
                for s in self.spends[:top]
            ),
        ]


def profile_call[T](
    fn: Callable[[], T],
    *,
    device: Device | None = None,
    label: str = "fn",
    calls: int = STEADY_CALLS,
    batches: int = 5,
) -> CallProfile:
    """Measure steady batches, native kernels and Python calls in separate passes."""
    if device is None:
        device = Device.current()
    sample = steady(fn, label=label, calls=calls, batches=batches, sync=device.sync)
    seconds, kernels, stream_us, gap = _traced(fn, calls, device)
    host = cProfile.Profile()
    host.runcall(_batch, fn, calls, device.sync)
    return CallProfile(
        steady=sample,
        spends=_spends(host, sample.min_us, calls),
        kernels=_launched(kernels, calls),
        stream_us=stream_us,
        activity_gap=gap,
        traced_us=None if seconds is None else seconds * MICROSECONDS_PER_SECOND / calls,
        device_us=None if seconds is None else _busy_us(kernels, calls),
        ladder=ladder(fn, device=device, calls=calls, batches=batches),
    )


def _batch[T](fn: Callable[[], T], calls: int, barrier: Callable[[], None]) -> float:
    """The seconds of one batch of `calls` calls of `fn` closed by `barrier`."""
    start = time.perf_counter()
    for _ in range(calls):
        fn()
    barrier()
    return time.perf_counter() - start


def _busy_us(kernels: Sequence[KernelTrace], calls: int) -> float:
    """The union of the kernels' device intervals, in microseconds a call."""
    covered = reach = 0
    for start, end in sorted((kernel.start_ns, kernel.end_ns) for kernel in kernels):
        covered += max(0, end - max(start, reach))
        reach = max(reach, end)
    return covered / calls / _NANOSECONDS_PER_MICROSECOND


def _launched(kernels: Sequence[KernelTrace], calls: int) -> tuple[Launched, ...]:
    """Each kernel name's launches and device time a call, the most device time first."""
    counts: defaultdict[str, int] = defaultdict(int)
    spent: defaultdict[str, int] = defaultdict(int)
    for kernel in kernels:
        counts[kernel.name] += 1
        spent[kernel.name] += kernel.duration_ns
    launched = (
        Launched(name=name, per_call=counts[name] / calls, us=spent[name] / calls / _NANOSECONDS_PER_MICROSECOND)
        for name in counts
    )
    return tuple(sorted(launched, key=lambda each: -each.us))


def _spends(host: cProfile.Profile, total_us: float, calls: int) -> tuple[Spend, ...]:
    """Each module's self time in `host` as its share of `total_us`, the largest first."""
    seconds: defaultdict[str, float] = defaultdict(float)
    counts: defaultdict[str, int] = defaultdict(int)
    heaviest: dict[str, tuple[float, str]] = {}
    for entry in host.getstats():
        where, function = _where(entry.code)
        seconds[where] += entry.inlinetime
        counts[where] += entry.callcount
        heaviest[where] = max(heaviest.get(where, (0.0, function)), (entry.inlinetime, function))
    scale = total_us / sum(seconds.values())
    spends = (
        Spend(where=where, top=heaviest[where][1], us=own * scale, calls=counts[where] / calls)
        for where, own in seconds.items()
    )
    return tuple(sorted(spends, key=lambda spend: -spend.us))


def _traced[T](
    fn: Callable[[], T], calls: int, device: Device
) -> tuple[float | None, Sequence[KernelTrace], float | None, str]:
    """Measure one batch using native activity or the stream clock."""
    if device.kind is not DeviceKind.GPU:
        return None, (), None, ""
    owner = Profiler.current()
    with Profiler.auto(device) if owner is None else nullcontext(owner) as session:
        batch = partial(_batch, fn, calls, device.sync)
        if session.collection.features & Feature.ACTIVITY:
            seconds, traced = Profiler.capture(batch, device=device)
            return seconds, traced.kernels, None, ""
        if session.device is not device:
            raise RuntimeError("stream profiling requires the same device as the active session")
        with session.measure("batch"):
            batch()
        interval = session.result().summaries[-1].stream_ms
        gap = session.activity_gap or "the active profiler did not enable kernel activity"
        return None, (), None if interval is None else interval * 1000 / calls, gap


def _where(code: CodeType | str) -> tuple[str, str]:
    """The module a profiled function belongs to, and the function's name.

    A krn module goes by its path in the package, another by its path in an installed package, and a native function
    by its own name for both."""
    if isinstance(code, str):
        return code, code
    path = Path(code.co_filename)
    parts = path.parts
    if path.is_relative_to(_PACKAGE):
        module = f"krn/{path.relative_to(_PACKAGE)}"
    else:
        module = "/".join(parts[parts.index("site-packages") + 1 :]) if "site-packages" in parts else path.name
    return module, code.co_qualname
