from collections.abc import Sequence
from itertools import pairwise

from rich.table import Table

from krn._internals.dataclass import value

from .._constants import NANOSECONDS_PER_MILLISECOND
from ..trace import ClockFit, KernelTrace, MemcpyTrace, MemsetTrace, busy_runs, common_clock, on_host

_MIN_GAP_NS = 10_000


@value
class DeviceGap:
    """One window in which no kernel or copy was executing.

    after: the activity that ended the busy run before this gap.
    before: the activity that starts the next busy run.
    """

    start_ns: int
    end_ns: int
    after: str = ""
    before: str = ""

    @property
    def duration_ms(self) -> float:
        return (self.end_ns - self.start_ns) / NANOSECONDS_PER_MILLISECOND


@value
class DeviceTimeline:
    """How much of the wall clock the device was actually working.

    span_ns: first activity start to last activity end.
    busy_ns: the union of activity intervals, so overlapping kernels count once.
    gaps: idle windows, longest first.
    unpositioned: kernels timed only by a device event pair; their duration is in the totals but they
        have no place on the timeline, so busy and idle time exclude them.
    """

    span_ns: int = 0
    busy_ns: int = 0
    activities: int = 0
    gaps: tuple[DeviceGap, ...] = ()
    unpositioned: int = 0

    @classmethod
    def from_traces(
        cls,
        kernels: Sequence[KernelTrace],
        memcpys: Sequence[MemcpyTrace] = (),
        memsets: Sequence[MemsetTrace] = (),
        *,
        top_gaps: int = 10,
        min_gap_ns: int = _MIN_GAP_NS,
        fit: ClockFit | None = None,
    ) -> DeviceTimeline:
        """Build the timeline from observed activity.

        top_gaps: how many idle windows to list, longest first.
        min_gap_ns: shorter windows are launch jitter rather than a stall: counted as idle,
            never listed.
        fit: places SESSION records on the host clock, so they join host records on one timeline.
        """
        common_clock((span.clock for span in (*kernels, *memcpys, *memsets)), fit)
        unpositioned = sum(not k.positioned for k in kernels)
        spans = [
            (on_host(k, k.start_ns, fit), on_host(k, k.end_ns, fit), k.name)
            for k in kernels
            if k.positioned and k.end_ns > k.start_ns
        ]
        spans += [
            (on_host(m, m.start_ns, fit), on_host(m, m.end_ns, fit), "memcpy") for m in memcpys if m.end_ns > m.start_ns
        ]
        spans += [
            (on_host(s, s.start_ns, fit), on_host(s, s.end_ns, fit), "memset") for s in memsets if s.end_ns > s.start_ns
        ]
        if not spans:
            return cls(unpositioned=unpositioned)
        runs = busy_runs(spans)
        gaps = [
            DeviceGap(start_ns=ended, end_ns=started, after=last, before=first)
            for (_, ended, _, last), (started, _, first, _) in pairwise(runs)
            if started - ended >= min_gap_ns
        ]

        # Latest end, not the last span's: a long kernel can outlast a later, shorter one.
        return cls(
            span_ns=runs[-1][1] - runs[0][0],
            busy_ns=sum(end - start for start, end, _, _ in runs),
            activities=len(spans),
            gaps=tuple(sorted(gaps, key=lambda g: g.end_ns - g.start_ns, reverse=True)[:top_gaps]),
            unpositioned=unpositioned,
        )

    @property
    def idle_ns(self) -> int:
        return max(self.span_ns - self.busy_ns, 0)

    @property
    def busy_pct(self) -> float:
        """Share of the span the device spent busy: a clock fraction, not SM occupancy."""
        return 100.0 * self.busy_ns / self.span_ns if self.span_ns else 0.0

    def __rich__(self) -> Table:
        table = Table(title="device timeline", title_style="bold")
        table.add_column("metric")
        table.add_column("value", justify="right")
        table.add_row("activities", f"{self.activities}")
        table.add_row("span", f"{self.span_ns / NANOSECONDS_PER_MILLISECOND:.2f} ms")
        table.add_row("busy", f"{self.busy_ns / NANOSECONDS_PER_MILLISECOND:.2f} ms")
        table.add_row("idle", f"{self.idle_ns / NANOSECONDS_PER_MILLISECOND:.2f} ms")
        table.add_row("busy share", f"{self.busy_pct:.1f}%")
        if self.unpositioned:
            table.add_row("unpositioned kernels", f"{self.unpositioned} (durations only, not placed)")
        for gap in self.gaps:
            table.add_row(f"gap {gap.after} → {gap.before}", f"{gap.duration_ms:.2f} ms")
        return table

    def __str__(self) -> str:
        return (
            f"span {self.span_ns / NANOSECONDS_PER_MILLISECOND:.1f} ms, "
            f"busy {self.busy_ns / NANOSECONDS_PER_MILLISECOND:.1f} ms, "
            f"busy share {self.busy_pct:.1f}%, {len(self.gaps)} listed gaps, "
            f"{self.unpositioned} kernels without timestamps"
        )
