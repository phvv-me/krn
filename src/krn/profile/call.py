"""A call measured on its host and on its device: its steady time, its host time by module, and the device's own
records of the kernels it ran, each read in a pass of its own so that no collector times another."""

import cProfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import CodeType
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from ..hw.enums import DeviceKind
from ._constants import MICROSECONDS_PER_SECOND, STEADY_CALLS
from .benchmark import BenchSample, steady
from .enums import Activity
from .ladder import Ladder, ladder
from .launched import Launched
from .profiler import Profiler
from .spend import Spend
from .trace import KernelTrace

if TYPE_CHECKING:
    from ..runtime.api import Device

_PACKAGE = Path(__file__).resolve().parent.parent
_NANOSECONDS_PER_MICROSECOND = 1e3


@value
class CallProfile:
    """A call's steady time, its spends on the host and its kernels on the device, each a call.

    The spends divide the best steady batch in the proportions of a batch under cProfile, whose own cost inflates
    every call it counts. The kernels come from a batch under the device's collector alone: `traced_us` is that
    batch's time a call, above the steady time by the collector's cost (and on Metal by one command buffer a launch),
    and `device_us` the union of its kernels' device intervals, so kernels that overlap count once. Both are None on
    a device that keeps no records, a CPU, whose kernels are host work. `ladder` is the call split into the layers it
    crosses, each timed apart (`ladder.ladder`), None for a call no held call or held launch answers."""

    steady: BenchSample
    spends: tuple[Spend, ...]
    kernels: tuple[Launched, ...]
    traced_us: float | None
    device_us: float | None
    ladder: Ladder | None = None

    def lines(self, top: int = 12) -> list[str]:
        """The steady time, the device's share with each kernel, then the `top` largest spends."""
        total = self.steady.min_us
        device = (
            "no device records: the device's kernels are host work"
            if self.traced_us is None or self.device_us is None
            else f"device busy {self.device_us:.2f} of {self.traced_us:.2f} us a traced call "
            f"({self.device_us / self.traced_us:.0%}), {sum(k.per_call for k in self.kernels):.2f} kernels a call"
        )
        return [
            f"{self.steady.label}: {total:.2f} us a call, the best of {self.steady.runs} batches; {device}",
            *(f"{k.per_call:8.2f} x {k.us:7.2f} us  {k.name}" for k in self.kernels),
            *(["layers, each timed apart (time, own cost, share):", *self.ladder.lines()] if self.ladder else []),
            *(
                f"{s.us:8.2f} us {s.us / total:6.1%} {s.calls:7.1f} calls  {s.where}"
                + ("" if s.top == s.where else f" ({s.top})")
                for s in self.spends[:top]
            ),
        ]


def profile_call[T](
    fn: Callable[[], T],
    *,
    device: Device,
    label: str = "fn",
    calls: int = STEADY_CALLS,
    batches: int = 5,
) -> CallProfile:
    """Time zero-arg `fn` in steady batches, then read one batch on `device` and one on its host.

    On a GPU, `Profiler.capture` gives the device's own kernel records (CUPTI on NVIDIA, the Metal collector on
    Apple); cProfile, through `sys.monitoring`, gives each module's self time and calls."""
    sample = steady(fn, label=label, calls=calls, batches=batches, sync=device.sync)
    seconds, kernels = _traced(fn, calls, device)
    host = cProfile.Profile()
    host.enable()
    _batch(fn, calls, device.sync)
    host.disable()
    return CallProfile(
        steady=sample,
        spends=_spends(host, sample.min_us, calls),
        kernels=_launched(kernels, calls),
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


def _traced[T](fn: Callable[[], T], calls: int, device: Device) -> tuple[float | None, Sequence[KernelTrace]]:
    """The seconds of one batch under the device's collector and the kernels it recorded; none on a CPU."""
    if device.kind is not DeviceKind.GPU:
        return None, ()
    seconds, traced = Profiler.capture(
        partial(_batch, fn, calls, device.sync), activities=Activity.KERNEL, device_index=device.ordinal or 0
    )
    return seconds, traced.kernels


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
