from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...structure import Decision, schedule_key
from ..trace import ClockFit, KernelTrace, LaunchSpan, MemcpyTrace, MemsetTrace
from .timeline import DeviceTimeline

if TYPE_CHECKING:
    from ...tracing import Invocation, Trace


@dataclass(frozen=True, kw_only=True)
class DeviceWork:
    """Observed launches and device records on their original clocks."""

    kernels: tuple[KernelTrace, ...] = ()
    memcpys: tuple[MemcpyTrace, ...] = ()
    memsets: tuple[MemsetTrace, ...] = ()
    launch_spans: tuple[LaunchSpan, ...] = ()
    clock_fit: ClockFit | None = None

    @property
    def kernel_ns(self) -> int | None:
        """Sum observed durations, including overlaps. Missing evidence has no duration."""
        return sum(k.duration_ns for k in self.kernels) if self.kernels else None

    def select(self, where: Callable[[LaunchSpan], bool]) -> DeviceWork:
        """Join selected launches by nonzero correlation ID within this capture."""
        spans = tuple(span for span in self.launch_spans if where(span))
        ids = {span.external_id for span in spans if span.external_id}
        return DeviceWork(
            launch_spans=spans,
            kernels=tuple(record for record in self.kernels if record.external_id in ids),
            memcpys=tuple(record for record in self.memcpys if record.external_id in ids),
            memsets=tuple(record for record in self.memsets if record.external_id in ids),
            clock_fit=self.clock_fit,
        )

    def for_measurement(self, call_id: int) -> DeviceWork:
        """Select work issued directly inside one Profiler.measure block."""
        if not isinstance(call_id, int) or isinstance(call_id, bool) or call_id < 1:
            raise ValueError("expected a positive measurement ID from Profiler.measure")
        return self.select(lambda span: span.call_id == call_id)

    def for_call(self, call: Trace) -> DeviceWork:
        """Select a named invocation and its descendants, independently of event filters."""
        if not call.path:
            raise ValueError("expected a named trace or one invocation from trace.calls(label)")
        return self.select(lambda span: span.call_path[: len(call.path)] == call.path)

    def for_invocation(self, invocation: Invocation | int, *, nested: bool = True) -> DeviceWork:
        """Join one scheduled execution to its device work."""
        from ...invocation import invocation_key

        key = invocation_key(invocation)
        if nested:
            return self.select(lambda span: key in span.invocation_path)
        return self.select(lambda span: span.invocation_id == key)

    def for_schedule(self, schedule: Decision | str) -> ScheduleActivity:
        """Keep launches owned by one schedule within the current selection."""
        key = schedule_key(schedule)
        work = self.select(lambda span: span.schedule_id == key)
        return ScheduleActivity(
            schedule_id=key,
            launch_spans=work.launch_spans,
            kernels=work.kernels,
            memcpys=work.memcpys,
            memsets=work.memsets,
            clock_fit=work.clock_fit,
        )

    def timeline(self, top_gaps: int = 10) -> DeviceTimeline:
        """Count overlapping activity once on a common clock."""
        return DeviceTimeline.from_traces(
            self.kernels, self.memcpys, self.memsets, top_gaps=top_gaps, fit=self.clock_fit
        )


@dataclass(frozen=True, kw_only=True)
class ScheduleActivity(DeviceWork):
    """Correlated work across all calls to one schedule."""

    schedule_id: str
