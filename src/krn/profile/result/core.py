# The `Profile`, the result of a profiling session, and what you do with it.

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING

from krn._internals.dataclass import value

from ...hw.peaks import PeakRates, PeakSource
from .._constants import BYTES_PER_KIBIBYTE, NANOSECONDS_PER_MILLISECOND
from ..enums import SpanKind
from ..trace import (
    ActivityRecord,
    BottleneckReport,
    ClockFit,
    KernelTrace,
    LaunchSpan,
    MemcpyTrace,
    MemsetTrace,
    RegionWindow,
)
from .efficiency import EfficiencyReport
from .enums import DeviceEvidence
from .models import RegionStat, RegionSummary
from .perfetto import write_trace
from .timeline import DeviceTimeline

if TYPE_CHECKING:
    from os import PathLike

# 1 is the mainboard-era file without launch, peak or schema fields; 2 has no launch spans; 3 has no joined records;
# 5 has neither the activity gap nor the failed launch spans
SCHEMA_VERSION = 6
_NESTED = frozenset({"peak", "clock_fit"})  # fields `save` writes by hand, not as flat JSON values


@value
class Profile:
    """One immutable result containing only evidence that was observed.

    Span timings, process GPU telemetry and native activities are independently optional, and
    a detected but unused GPU creates no output, so `device_evidence` says whether silence
    was expected. `activity_gap` says why native activity is missing where the default asked for it.
    """

    host: str = ""
    device: str = ""
    hardware_id: str = ""  # the identity token of the GPU the session read; "" when no GPU was read
    device_evidence: DeviceEvidence = DeviceEvidence.UNSOUGHT
    activity_gap: str = ""
    summaries: tuple[RegionSummary, ...] = ()
    windows: tuple[RegionWindow, ...] = ()
    kernels: tuple[KernelTrace, ...] = ()
    memcpys: tuple[MemcpyTrace, ...] = ()
    memsets: tuple[MemsetTrace, ...] = ()
    activities: tuple[ActivityRecord, ...] = ()  # runtime/driver/sync/... when enabled
    dropped_spans: int = 0
    dropped_samples: int = 0  # device readings a span's bounded buffer evicted before it closed
    dropped_activities: int = 0
    dropped_launch_spans: int = 0  # the oldest host spans of launches and copies, evicted once `max_spans` is full
    unmatched_spans: int = 0  # launch spans of a collected activity kind that no device record names
    unjoined_records: int = 0  # device records whose launch span an eviction dropped
    foreign_records: int = 0  # device records no launch names: work krn did not launch, counted and not attributed
    launch_spans: tuple[LaunchSpan, ...] = ()  # the host spans of the launches and copies, joined to device records
    clock_fit: ClockFit | None = None  # the session's device-to-host clock map, None when it has none
    peak: PeakRates | None = None
    coherent: bool | None = None
    arch_key: str | None = None
    compute_units: int | None = None

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Profile:
        """Load a profile saved by :meth:`save`, or a mainboard-era file that predates the launch fields.

        Files without `schema_version` are version 1; a version this module does not read is refused.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        version = raw.get("schema_version", 1)
        if not 1 <= version <= SCHEMA_VERSION:
            raise ValueError(f"profile schema {version} is unreadable: this krn reads 1 to {SCHEMA_VERSION}")
        peak = raw.get("peak")
        return cls(
            host=raw["host"],
            device=raw["device"],
            hardware_id=raw.get("hardware_id", ""),
            device_evidence=DeviceEvidence(raw["device_evidence"]),
            activity_gap=raw.get("activity_gap", ""),
            summaries=tuple(RegionSummary(**r) for r in raw["summaries"]),
            windows=tuple(RegionWindow(**r) for r in raw["windows"]),
            kernels=tuple(KernelTrace(**r) for r in raw["kernels"]),
            memcpys=tuple(MemcpyTrace(**r) for r in raw["memcpys"]),
            memsets=tuple(MemsetTrace(**r) for r in raw.get("memsets", ())),
            activities=tuple(ActivityRecord(**r) for r in raw["activities"]),
            launch_spans=tuple(LaunchSpan(**(r | {"kind": SpanKind(r["kind"])})) for r in raw.get("launch_spans", ())),
            dropped_spans=raw["dropped_spans"],
            dropped_samples=raw.get("dropped_samples", 0),
            dropped_activities=raw["dropped_activities"],
            dropped_launch_spans=raw.get("dropped_launch_spans", 0),
            unmatched_spans=raw.get("unmatched_spans", 0),
            unjoined_records=raw.get("unjoined_records", 0),
            foreign_records=raw.get("foreign_records", 0),
            clock_fit=None if raw.get("clock_fit") is None else ClockFit(**raw["clock_fit"]),
            coherent=raw.get("coherent"),
            arch_key=raw.get("arch_key"),
            compute_units=raw.get("compute_units"),
            peak=None
            if peak is None
            else PeakRates(
                memory_bandwidth_gbs=peak["memory_bandwidth_gbs"],
                memory_bandwidth_source=None
                if peak["memory_bandwidth_source"] is None
                else PeakSource(peak["memory_bandwidth_source"]),
                flops=peak["flops"],
                flops_sources={k: PeakSource(v) for k, v in peak["flops_sources"].items()},
            ),
        )

    @staticmethod
    def _region_text(stats: list[RegionStat]) -> str:
        """Plain-text per-name table for `report`."""
        if not stats:
            return "No regions recorded."
        rows = [f"{'region':<30}{'calls':>6}{'total ms':>10}{'avg ms':>9}{'peak MB':>10}"]
        rows += [
            f"{s.name:<30}{s.calls:>6d}{s.total_ms:>10.2f}{s.avg_ms:>9.2f}"
            f"{'?' if s.peak_memory_bytes is None else f'{s.peak_memory_bytes / BYTES_PER_KIBIBYTE**2:.1f}':>10}"
            for s in stats
        ]
        return "\n".join(rows)

    def __str__(self) -> str:
        return self.report()

    def _device_section(self) -> str:
        """The device lines. The activity gap is named whatever the sampler read, since a reading is no activity."""
        lines: list[str] = []
        if self.activity_gap:
            lines.append(f"device activity unavailable: {self.activity_gap}")
        if self.device_evidence is DeviceEvidence.ABSENT:
            lines.append("no device evidence collected: asked for it and observed none")
        if self.device_evidence is DeviceEvidence.INCOMPLETE:
            lines.append(
                f"incomplete: {self.unmatched_spans} launch spans have no device record, so the GPU evidence is partial"
            )
        return "Device\n" + "\n".join(lines) if lines else ""

    def _foreign_section(self) -> str:
        if not self.foreign_records:
            return ""
        return (
            "Foreign work\n"
            f"{self.foreign_records} device records name no launch span: work krn did not launch, "
            "counted and not attributed"
        )

    def _gpu_section(self) -> str:
        if not (self.kernels or self.memcpys or self.memsets or self.activities):
            return ""
        report = self.trace_report()
        return (
            "GPU activity\n"
            f"{len(self.kernels)} kernels, {len(self.memcpys)} copies, {len(self.memsets)} memsets, "
            f"{len(self.activities)} other activities, "
            f"{report.total_kernel_ns / NANOSECONDS_PER_MILLISECOND:.2f} ms kernel time"
        )

    def _limit_section(self) -> str:
        drops = []
        if self.dropped_spans:
            drops.append(f"{self.dropped_spans} oldest spans dropped")
        if self.dropped_samples:
            drops.append(f"{self.dropped_samples} oldest device samples dropped")
        if self.dropped_activities:
            drops.append(f"{self.dropped_activities} GPU activities dropped")
        if self.dropped_launch_spans:
            drops.append(f"{self.dropped_launch_spans} oldest launch spans dropped")
        if self.unjoined_records:
            drops.append(f"{self.unjoined_records} device records outlived their dropped launch span")
        if not drops:
            return ""
        return "Capture limit\n" + "\n".join(drops)

    def _spans_section(self) -> str:
        if not self.summaries:
            return ""
        return f"Spans\n{Profile._region_text(self.stats())}"

    def bottlenecks(self, top: int = 10) -> list[RegionStat]:
        """The slowest region names by total wall time."""
        return self.stats()[:top]

    def efficiency(
        self,
        *,
        sm_count: int | None = None,
        peak_bandwidth_gbs: float | None = None,
        bytes_moved: int | None = None,
        blocks_per_sm: int = 1,
        top: int = 12,
    ) -> EfficiencyReport:
        """Per-kernel launch shape, wave quantisation and achieved bandwidth.

        Exposes a grid whose final wave leaves most block slots empty, which a duration
        ranking or the timeline reads as busy.
        """
        return EfficiencyReport.build(
            self.kernels,
            sm_count=self.compute_units if sm_count is None else sm_count,
            peak_bandwidth_gbs=peak_bandwidth_gbs
            if peak_bandwidth_gbs is not None
            else (self.peak.memory_bandwidth_gbs if self.peak is not None else None),
            bytes_moved=bytes_moved,
            blocks_per_sm=blocks_per_sm,
            top=top,
        )

    def perfetto(self, path: str | PathLike[str]) -> None:
        """Write a Perfetto/Chrome timeline (open at ui.perfetto.dev)."""
        write_trace(self, path)

    def report(self) -> str:
        """A plain-text report containing only populated evidence sections."""
        sections = [
            self._spans_section(),
            self._gpu_section(),
            self._device_section(),
            self._foreign_section(),
            self._limit_section(),
        ]
        return "\n\n".join(section for section in sections if section) or "No profiling data collected."

    def save(self, path: str | PathLike[str]) -> None:
        """Persist to JSON so a later run can :meth:`load` it."""
        raw = {field.name: getattr(self, field.name) for field in fields(self) if field.name not in _NESTED}
        raw = {
            key: [asdict(item) for item in value] if isinstance(value, tuple) else value for key, value in raw.items()
        }
        raw["clock_fit"] = None if self.clock_fit is None else asdict(self.clock_fit)
        raw["schema_version"] = SCHEMA_VERSION
        raw["peak"] = (
            None
            if self.peak is None
            else {
                "memory_bandwidth_gbs": self.peak.memory_bandwidth_gbs,
                "memory_bandwidth_source": self.peak.memory_bandwidth_source,
                "flops": dict(self.peak.flops),
                "flops_sources": dict(self.peak.flops_sources),
            }
        )
        Path(path).write_text(json.dumps(raw), encoding="utf-8", newline="\n")

    def stats(self) -> list[RegionStat]:
        """Per-name aggregates (calls/total/avg/peak), slowest total first."""
        return RegionStat.aggregate(self.summaries)

    def timeline(self, top_gaps: int = 10) -> DeviceTimeline:
        """Busy/idle accounting over observed activity, with the longest idle windows.

        A pipeline that reads kernel-bound is often idle between launches. Kernels timed only by a
        device event pair have no position, so they are counted in `unpositioned` and not in busy time.
        """
        return DeviceTimeline.from_traces(
            self.kernels, self.memcpys, self.memsets, top_gaps=top_gaps, fit=self.clock_fit
        )

    def trace_report(self, top: int = 10) -> BottleneckReport:
        """Deep GPU-time ranking (compute/copy split, hot regions and kernels)."""
        return BottleneckReport.from_traces(
            self.windows, self.kernels, self.memcpys, top, memsets=self.memsets, fit=self.clock_fit
        )
