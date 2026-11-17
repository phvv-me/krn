"""Chrome trace-event JSON: one process per clock domain, except that a session's fit puts its device records on the
host clock, where they share one timeline with the host windows."""

import json
from collections.abc import Iterable
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from ..formats.protocols import Json, TraceEvent
from ..trace import HOST_CLOCK, MemcpyTrace, clock_on, on_host

if TYPE_CHECKING:
    from ..trace import ActivityRecord, ClockFit, KernelTrace, LaunchSpan, MemsetTrace, RegionWindow
    from . import Profile

    type _Span = KernelTrace | MemcpyTrace | MemsetTrace | ActivityRecord | RegionWindow | LaunchSpan

_NS_PER_US = 1000.0
_REGIONS, _KERNELS, _MEMCPYS, _ACTIVITIES, _LAUNCHES, _MEMSETS, _INTERNAL = 1, 2, 3, 4, 5, 6, 7
_TRACKS = {
    _REGIONS: "regions",
    _KERNELS: "GPU kernels",
    _MEMCPYS: "GPU memcpy",
    _MEMSETS: "GPU memset",
    _INTERNAL: "krn internal",
    _ACTIVITIES: "API & activity",
    _LAUNCHES: "launch spans",
}


def _meta(name: str, tid: int, label: str, pid: int) -> TraceEvent:
    return {"ph": "M", "name": name, "pid": pid, "tid": tid, "args": {"name": label}}


def _timed(name: str, tid: int, start_ns: int, dur_ns: float, pid: int, args: dict[str, Json]) -> TraceEvent:
    return {
        "ph": "X",
        "name": name,
        "pid": pid,
        "tid": tid,
        "ts": start_ns / _NS_PER_US,
        "dur": dur_ns / _NS_PER_US,
        "args": args,
    }


def _flow(phase: str, external_id: int, start_ns: int, origin: int, pid: int, tid: int) -> TraceEvent:
    """One end of the arrow from a launch span to the kernel or copy that carries its external correlation id."""
    return {
        "ph": phase,
        "name": "launch",
        "cat": "launch",
        "id": external_id,
        "pid": pid,
        "tid": tid,
        "ts": (start_ns - origin) / _NS_PER_US,
        "bp": "e",
    }


def _on_host[Record: _Span](record: Record, fit: ClockFit | None) -> Record:
    """The record moved onto the host clock through the session's fit, unchanged where the fit maps nothing."""
    return replace(
        record,
        start_ns=on_host(record, record.start_ns, fit),
        end_ns=on_host(record, record.end_ns, fit),
        clock=clock_on(record, fit),
    )


def _origins(records: Iterable[_Span]) -> dict[str, int]:
    origins: dict[str, int] = {}
    for record in records:
        origins[record.clock] = min(origins.get(record.clock, record.start_ns), record.start_ns)
    return origins or {"host": 0}


def write_trace(profile: Profile, path: str | PathLike[str]) -> None:
    """Normalize each clock independently; under the session's fit, device records join the host clock and share its
    origin, so no host/device synchronization is implied without one. Each launch span gets its own track, and an arrow
    joins it to the kernel or copy of its external id where the two share a clock."""
    fit = profile.clock_fit
    windows = [_on_host(window, fit) for window in profile.windows]
    kernels = [_on_host(kernel, fit) for kernel in profile.kernels if kernel.positioned]
    copies = [_on_host(copy, fit) for copy in profile.memcpys if not copy.internal]
    memsets = [_on_host(memset, fit) for memset in profile.memsets if not memset.internal]
    internal = [_on_host(record, fit) for record in (*profile.memcpys, *profile.memsets) if record.internal]
    spans = profile.launch_spans
    origins = _origins((*windows, *kernels, *copies, *memsets, *internal, *profile.activities, *spans))
    processes = {clock: index for index, clock in enumerate(sorted(origins))}
    events: list[TraceEvent] = []
    for clock, pid in processes.items():
        note = "one timeline through its fit" if fit is not None and clock == HOST_CLOCK else "independent origin"
        label = f"{profile.device or 'krn'} ({clock}; {note})"
        events.append(_meta("process_name", 0, label, pid))
        events.extend(_meta("thread_name", tid, label, pid) for tid, label in _TRACKS.items())
    for window in windows:
        events.append(
            _timed(
                window.name,
                _REGIONS,
                window.start_ns - origins[window.clock],
                window.end_ns - window.start_ns,
                processes[window.clock],
                {},
            )
        )
    for kernel in kernels:
        events.append(
            _timed(
                kernel.name,
                _KERNELS,
                kernel.start_ns - origins[kernel.clock],
                kernel.duration_ns,
                processes[kernel.clock],
                {
                    "grid": kernel.grid,
                    "block": kernel.block,
                    "registers": kernel.registers,
                    "external_id": kernel.external_id,
                },
            )
        )
    for copy in copies:
        events.append(
            _timed(
                copy.kind,
                _MEMCPYS,
                copy.start_ns - origins[copy.clock],
                copy.duration_ns,
                processes[copy.clock],
                {"bytes": copy.bytes_moved, "GB/s": round(copy.bandwidth_gbps, 1), "external_id": copy.external_id},
            )
        )
    for memset in memsets:
        events.append(
            _timed(
                "memset",
                _MEMSETS,
                memset.start_ns - origins[memset.clock],
                memset.duration_ns,
                processes[memset.clock],
                {"bytes": memset.bytes_set, "value": memset.value, "external_id": memset.external_id},
            )
        )
    for record in internal:
        label = record.kind if isinstance(record, MemcpyTrace) else "memset"
        events.append(
            _timed(
                f"{label} for {record.launch}",
                _INTERNAL,
                record.start_ns - origins[record.clock],
                record.duration_ns,
                processes[record.clock],
                {"launch": record.launch, "external_id": record.external_id},
            )
        )
    for span in spans:
        events.append(
            _timed(
                span.name,
                _LAUNCHES,
                span.start_ns - origins[span.clock],
                span.end_ns - span.start_ns,
                processes[span.clock],
                {"external_id": span.external_id, "kind": span.kind, "stream": span.stream, "failed": span.failed},
            )
        )
    landings = {
        record.external_id: (record, tid)
        for tid, records in ((_KERNELS, kernels), (_MEMCPYS, copies), (_MEMSETS, memsets), (_INTERNAL, internal))
        for record in records
        if record.external_id
    }
    for span in spans:  # an arrow joins a span to its record only where both read on one clock
        if span.external_id in landings and landings[span.external_id][0].clock == span.clock:
            record, tid = landings[span.external_id]
            events.append(
                _flow("s", span.external_id, span.start_ns, origins[span.clock], processes[span.clock], _LAUNCHES)
            )
            events.append(
                _flow("f", span.external_id, record.start_ns, origins[record.clock], processes[record.clock], tid)
            )
    for activity in profile.activities:
        events.append(
            _timed(
                activity.name,
                _ACTIVITIES,
                activity.start_ns - origins[activity.clock],
                activity.duration_ns,
                processes[activity.clock],
                {"kind": activity.kind, "correlation": activity.correlation_id},
            )
        )
    if not profile.windows:
        elapsed_ns = 0
        for summary in profile.summaries:
            events.append(
                _timed(
                    summary.name,
                    _REGIONS,
                    elapsed_ns,
                    summary.wall_ms * 1e6,
                    0,
                    {"layout": "sequential summaries; timestamps unavailable"},
                )
            )
            elapsed_ns += int(summary.wall_ms * 1e6)
    Path(path).write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}), encoding="utf-8", newline="\n")
