"""The speed of one cell of the math table: what its function adds to a launch over a million elements.

A cell is timed beside its floor, the launch that only copies the same elements to a tensor of their type. The two
share the launch, the reads and the writes, so their difference is the function alone. Both hold their elements on
the device, so no copy to or from the host is timed.

The host clock times the synchronized call, back to back with the call before it, under the fixed counts of the harness
that times the examples (`kbench.Protocol`): a warmup, then 2000 isolated calls, enough for the 95 per cent interval of
the median to reach half a per cent of it (`SETTLED`). Nothing is flushed between samples, as that harness does for a
whole kernel: a flush leaves the elements cold, which hid the function behind the memory on a CPU and left an Apple GPU
between 2 clock states (2026-11-20). A launch costs 0.2 to 0.4 ms on every device, which a million elements do not hide,
so where the device has a clock of its own, which krn's profiler reads around the same call, the difference is taken on
it. That clock is read in rounds, the floor and the cell in turn, each round after a heavy launch: an Apple GPU steps
its clock down every 0.6 s under a load as light as these launches, to 4.6 times slower in the end, and half a second of
copies of 32 million elements brings it back to its working clock. One more call inside a window of krn's profiler names
what the kernel used: its threads, its registers a thread and its occupancy.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

from kbench.protocol import Protocol, Stats

import krn
from krn import types as T
from krn.profile.bench.host import KrnWindow

from ..readers import Steady
from .cells import copied
from .constants import ELEMENTS, SETTLED, STEADY

ROUNDS, ROUND_CALLS = 6, 10  # the device clock's rounds, and the calls of the floor and of the cell in each
SETTLE_CALLS = 2  # the calls after a heavy launch that are not kept: they read up to 3 times longer on an RTX 4090
HEAVY_ELEMENTS = ELEMENTS << 5  # the f32 elements of the copy that holds a device at its working clock
HEAVY_SECONDS = 0.5  # the copies before each round, which an Apple GPU that sat idle 15 s needed
HALF_WIDTH = 1.96 * 1.2533  # the 95 per cent interval of a median over its spread, for a series of one sample


@dataclass(frozen=True)
class Speed:
    """How fast a cell ran, each field a column of its record; a time is in nanoseconds an element.

    nanoseconds: the median of the host series, which holds the launch.
    spread, samples: the robust coefficient of variation of that series and its length.
    settled: the 2 medians of `alone` reached the protocol's interval, with no drift past its bounds.
    device_nanoseconds: the median on the device clock, and 0 where the device has none, as a CPU.
    floor_nanoseconds, floor_device_nanoseconds: the same 2 medians of the floor.
    alone: the cell beyond its floor, on the device clock where there is one and on the host clock elsewhere.
    alone_within: the half width of the 95 per cent interval of `alone`; a function within it of 0 is not resolved.
    registers, threads, occupancy: the kernel as the profiler saw it, each 0 where the window does not read it.
    unprofiled: why the profiler named no kernel, where it named none.
    """

    nanoseconds: float = 0.0
    spread: float = 0.0
    samples: int = 0
    settled: bool = False
    device_nanoseconds: float = 0.0
    floor_nanoseconds: float = 0.0
    floor_device_nanoseconds: float = 0.0
    alone: float = 0.0
    alone_within: float = 0.0
    registers: int = 0
    threads: int = 0
    occupancy: float = 0.0
    unprofiled: str = ""


def measured(
    call: Callable[[], None], floor: Callable[[], None], device: krn.host.Device, protocol: Protocol = STEADY
) -> Speed:
    """The speed of `call` beside `floor`, each one kernel over `ELEMENTS` elements already on `device`."""
    below, cell = Steady(floor, device), Steady(call, device)
    base, host = protocol.measure(below).host, protocol.measure(cell).host
    clocks = _on_device(below, cell, device)
    lower, upper = clocks or (base, host)
    alone, within = _beyond(upper, lower)
    timed = Speed(
        nanoseconds=host.median_ns / ELEMENTS,
        spread=host.rcv,
        samples=host.n,
        settled=_settled(lower, protocol) and _settled(upper, protocol),
        device_nanoseconds=clocks[1].median_ns / ELEMENTS if clocks else 0.0,
        floor_nanoseconds=base.median_ns / ELEMENTS,
        floor_device_nanoseconds=clocks[0].median_ns / ELEMENTS if clocks else 0.0,
        alone=alone,
        alone_within=within,
    )
    return _profiled(timed, cell)


def _beyond(cell: Stats, floor: Stats) -> tuple[float, float]:
    """What `cell` takes beyond `floor` and the half width of that difference, in nanoseconds an element."""
    widths = [HALF_WIDTH * series.rcv * series.median_ns / math.sqrt(series.n) for series in (cell, floor)]
    return (cell.median_ns - floor.median_ns) / ELEMENTS, math.hypot(*widths) / ELEMENTS


@cache
def _heavy(device: krn.host.Device) -> Steady[None]:
    """A launch that holds `device` at its working clock: a copy of `HEAVY_ELEMENTS` f32 elements."""
    held, out = (krn.empty(HEAVY_ELEMENTS, dtype=T.f32, device=device) for _ in range(2))
    bound = copied[device]
    return Steady(lambda: bound(held, out), device)


def _on_device(floor: Steady[None], cell: Steady[None], device: krn.host.Device) -> tuple[Stats, Stats] | None:
    """The floor and the cell on the device's own clock, or None where the device has no such clock.

    Each of `ROUNDS` rounds is `HEAVY_SECONDS` of the heavy launch, then the calls of the floor and those of the
    cell (`_clocked`), so the 2 series are read in turn at one clock of the device."""
    if not cell.device_timed:
        return None
    heavy = _heavy(device)
    floors: list[int] = []
    cells: list[int] = []
    for _ in range(ROUNDS):
        until = time.perf_counter() + HEAVY_SECONDS
        while time.perf_counter() < until:
            heavy.call(device=False)
        floors += _clocked(floor)
        cells += _clocked(cell)
    return Stats(samples=tuple(floors)), Stats(samples=tuple(cells))


def _clocked(callee: Steady[None]) -> list[int]:
    """The device clock of `ROUND_CALLS` calls, in nanoseconds, after `SETTLE_CALLS` calls it drops."""
    times = [callee.call(device=True).device_ns for _ in range(SETTLE_CALLS + ROUND_CALLS)]
    kept = [time for time in times[SETTLE_CALLS:] if time]
    if len(kept) < ROUND_CALLS:
        raise RuntimeError("the device clock read no kernel in a launch")
    return kept


def _settled(series: Stats, protocol: Protocol) -> bool:
    """Whether the median of `series` is known to the protocol's interval, with no drift past its bounds."""
    known = HALF_WIDTH * series.rcv / math.sqrt(series.n) <= SETTLED
    return known and protocol.drift_low <= series.drift <= protocol.drift_high


def _profiled(timed: Speed, callee: Steady[None]) -> Speed:
    """`timed` with the kernel of one more call as krn's profiler saw it, or with why it named none.

    The window is krn's own on every device. The harness's window on an NVIDIA card is mainboard's CUPTI client,
    after which krn's device clock read no kernel for the rest of the process (2026-11-20)."""
    if not callee.device_timed:
        return replace(timed, unprofiled="the device has no activity window")
    kernels = KrnWindow().window(callee, None).kernels or ()
    if not kernels:
        return replace(timed, unprofiled="the window names no kernel")
    top = max(kernels, key=lambda kernel: kernel.duration_ns)
    return replace(timed, registers=top.registers, threads=top.threads or 0, occupancy=top.occupancy_pct)
