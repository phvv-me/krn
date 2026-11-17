# Native activity records, span attribution, and bottleneck ranking.

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from enum import StrEnum, auto
from statistics import linear_regression
from types import TracebackType
from typing import TYPE_CHECKING

from krn._internals.dataclass import value

from ..errors import TargetError
from .enums import Activity, SpanKind

if TYPE_CHECKING:
    from cupti.records import KernelActivity, MemcpyActivity, MemsetActivity

_NANOSECONDS_PER_MICROSECOND = 1000.0


_MEMCPY_KIND = dict(
    enumerate(("unknown", "HtoD", "DtoH", "HtoA", "AtoH", "AtoA", "AtoD", "DtoA", "DtoD", "HtoH", "PtoP"))
)
_MAX_THREADS_PER_BLOCK = 1024  # the hardware block cap, the block-fill denominator
_OUTSIDE = "(outside regions)"  # a kernel that no region of its session held
_UNKNOWN_REGION = "(region unknown)"  # an event-timed kernel with no launch span, which has no timestamp to bin
# Clock of a kernel timed only by a device event pair: its duration is real, its position is not.
UNPOSITIONED = "cuda-events"
HOST_CLOCK = "host"
SESSION_CLOCK = "cupti-session"  # the CUPTI clock of a session whose ClockFit maps it onto the host clock


class CalibrationScope(StrEnum):
    """How a clock domain relates to the host clock, which decides whether its records may join host records.

    HOST: the host's own clock, which needs no transform.
    SESSION: a device clock with a linear transform to the host, fitted from timestamps at the session's start and end.
    UNCALIBRATED: a device clock with no recorded transform to the host, so its records stand alone.
    """

    HOST = auto()
    SESSION = auto()
    UNCALIBRATED = auto()


def scope_of(clock: str) -> CalibrationScope:
    if clock == HOST_CLOCK:
        return CalibrationScope.HOST
    if clock == SESSION_CLOCK:
        return CalibrationScope.SESSION
    return CalibrationScope.UNCALIBRATED


@value
class ClockFit:
    """A linear map from a device clock to the host clock: host = slope * device + offset, in nanoseconds."""

    slope: float
    offset: float

    @classmethod
    def fit(cls, samples: Sequence[tuple[int, int]]) -> ClockFit:
        """The least-squares line through (device, host) timestamp pairs; two pairs at distinct times fit it exactly."""
        devices, hosts = zip(*samples, strict=True)
        if len(set(devices)) < 2:
            raise ValueError("a clock fit needs samples at two distinct device times")
        slope, offset = linear_regression(devices, hosts)
        return cls(slope=slope, offset=offset)

    def to_host(self, device_ns: int) -> float:
        return self.slope * device_ns + self.offset


def on_host(record: TimedRecord, timestamp: int, fit: ClockFit | None) -> int:
    """A timestamp of the record's clock on the host clock: a SESSION one through `fit`, any other unchanged.

    Without a fit a SESSION timestamp stays on the device clock, which `common_clock` admits only for a timeline
    with no host record to join.
    """
    if fit is not None and record.calibration is CalibrationScope.SESSION:
        return round(fit.to_host(timestamp))
    return timestamp


def clock_on(record: TimedRecord, fit: ClockFit | None) -> str:
    """The clock a record's timestamps read on after `on_host`."""
    return HOST_CLOCK if fit is not None and record.calibration is CalibrationScope.SESSION else record.clock


def _duration(record: KernelTrace | MemcpyTrace | MemsetTrace, fit: ClockFit | None) -> int:
    """The record's duration on the clock `on_host` places it on, its device duration when no fit maps it."""
    return on_host(record, record.end_ns, fit) - on_host(record, record.start_ns, fit)


@value
class TimedRecord:
    """The fields every timed record shares: its clock domain, and the device, context, stream and call that issued it.

    clock: the domain its timestamps are read on. `calibration` follows from it, so a record cannot name a domain and
        a scope that disagree.
    device_id, context_id, stream_id: None when the native record carries none.
    correlation_id: the runtime call that issued the record, 0 when it has none.
    external_id: the krn launch span whose CUPTI external correlation id the call carried, 0 when it has none.
    """

    clock: str = "device"
    device_id: int | None = None
    context_id: int | None = None
    stream_id: int | None = None
    correlation_id: int = 0
    external_id: int = 0

    @property
    def calibration(self) -> CalibrationScope:
        return scope_of(self.clock)


@value
class DeviceTrace(TimedRecord):
    """A device record after its join to the launch span that issued it.

    target: the krn target that issued it, read from its span; empty when no span names it.
    stream: the identity of the krn Stream that issued it, 0 when no span names it.
    region: the span path open where it was enqueued, empty when it must be binned by time.
    internal: krn issued it for its own bookkeeping, so a report folds it into `launch` rather than the caller's work.
    launch: the kernel an internal record serves, empty for the caller's own work.
    """

    target: str = ""
    stream: int = 0
    region: str = ""
    internal: bool = False
    launch: str = ""


@value
class KernelTrace(DeviceTrace):
    """One GPU kernel execution in device-clock nanoseconds, with its CUPTI launch shape.

    correlation_id: the runtime call that launched it, a separate host-clock activity; the
        join that attributes a kernel to its callsite rather than only to its region.
    An event-timed kernel (clock `UNPOSITIONED`) carries start_ns 0 and its duration as end_ns;
    timelines, busy time and time binning skip it, while duration aggregates keep it.
    """

    name: str = ""
    start_ns: int = 0
    end_ns: int = 0
    grid: str = ""
    block: str = ""
    static_shared_mem: int = 0
    dynamic_shared_mem: int = 0
    registers: int = 0  # registers per thread, from the CUPTI record
    local_bytes: int | None = None  # spill bytes per thread of the launched function, from its launch span
    occupancy_pct: float | None = None  # theoretical occupancy at this launch's geometry, from its launch span
    submitted_ns: int = 0  # host clock when the launch was handed to the driver; 0 where the tracer reads none

    @classmethod
    def from_activity(cls, act: KernelActivity) -> KernelTrace:
        """Build from a CUPTI CONCURRENT_KERNEL activity (snake_case attributes)."""
        return cls(
            name=act.name,
            start_ns=act.start,
            end_ns=act.end,
            grid=f"{act.grid_x}x{act.grid_y}x{act.grid_z}",
            block=f"{act.block_x}x{act.block_y}x{act.block_z}",
            static_shared_mem=act.static_shared_memory,
            dynamic_shared_mem=act.dynamic_shared_memory,
            registers=act.registers_per_thread,
            correlation_id=getattr(act, "correlation_id", 0),
            device_id=getattr(act, "device_id", None),
            context_id=getattr(act, "context_id", None),
            stream_id=getattr(act, "stream_id", None),
            clock="cupti",
        )

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns

    @property
    def positioned(self) -> bool:
        """Whether start and end are real device timestamps rather than a duration alone."""
        return self.clock != UNPOSITIONED

    @property
    def duration_us(self) -> float:
        return self.duration_ns / _NANOSECONDS_PER_MICROSECOND

    @property
    def block_fill_pct(self) -> float:
        """Threads per block over the 1024-thread block cap, a launch-shape ratio rather than occupancy.

        It is not an upper bound on occupancy: a small block fills a multiprocessor through its co-resident blocks,
        and the CUPTI activity record carries no resident-warp count to measure it.
        """
        return 100.0 * self.threads_per_block / _MAX_THREADS_PER_BLOCK

    @property
    def threads(self) -> int:
        """Every thread the launch started: its grid blocks times the threads of a block."""
        return self.threads_per_block * math.prod(int(dim) if dim.isdigit() else 1 for dim in self.grid.split("x"))

    @property
    def threads_per_block(self) -> int:
        """The product of the block dimensions, a non-numeric one counting as 1."""
        return math.prod(int(dim) if dim.isdigit() else 1 for dim in self.block.split("x"))

    @property
    def wait_ns(self) -> int | None:
        """How long the launch waited between its submit and its first instruction on the device.

        It holds the driver's scheduling and the queue ahead of the kernel, and it grows when the device was idle and
        has to wake. None where the tracer reads no submit time."""
        return self.start_ns - self.submitted_ns if self.submitted_ns else None


@value
class MemcpyTrace(DeviceTrace):
    """One memory copy in device-clock nanoseconds, with its direction and bytes moved.

    correlation_id: the runtime call that issued the copy, as on a kernel.
    """

    kind: str = "unknown"
    start_ns: int = 0
    end_ns: int = 0
    bytes_moved: int = 0

    @classmethod
    def from_activity(cls, act: MemcpyActivity) -> MemcpyTrace:
        """Build from a CUPTI MEMCPY activity (snake_case attributes)."""
        return cls(
            kind=_MEMCPY_KIND.get(act.copy_kind, f"kind_{act.copy_kind}"),
            start_ns=act.start,
            end_ns=act.end,
            bytes_moved=getattr(act, "bytes", 0),
            correlation_id=getattr(act, "correlation_id", 0),
            device_id=getattr(act, "device_id", None),
            context_id=getattr(act, "context_id", None),
            stream_id=getattr(act, "stream_id", None),
            clock="cupti",
        )

    @property
    def bandwidth_gbps(self) -> float:
        return self.bytes_moved / self.duration_ns if self.duration_ns > 0 else 0.0

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@value
class MemsetTrace(DeviceTrace):
    """One device memset in device-clock nanoseconds, with the byte value written and the bytes it covered.

    correlation_id: the runtime call that issued the memset, as on a kernel.
    """

    value: int = 0
    start_ns: int = 0
    end_ns: int = 0
    bytes_set: int = 0

    @classmethod
    def from_activity(cls, act: MemsetActivity) -> MemsetTrace:
        """Build from a CUPTI MEMSET activity (snake_case attributes)."""
        return cls(
            value=act.value,
            start_ns=act.start,
            end_ns=act.end,
            bytes_set=act.bytes,
            correlation_id=getattr(act, "correlation_id", 0),
            device_id=getattr(act, "device_id", None),
            context_id=getattr(act, "context_id", None),
            stream_id=getattr(act, "stream_id", None),
            clock="cupti",
        )

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@value
class ActivityRecord(TimedRecord):
    """A timed activity of a kind beyond kernel/memcpy.

    kind: the `Activity.label` (`memset`, `runtime`, `driver`, `sync`, ...).
    name: the API function for runtime/driver, else the kind label.
    """

    kind: str = ""
    name: str = ""
    start_ns: int = 0
    end_ns: int = 0

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@value
class RegionWindow(TimedRecord):
    """A span's window, used to attribute kernels by timestamp: host-clock for a host span, device-clock otherwise.

    thread: the host thread that opened the span, the correlation of its host work; None when unknown.
    """

    name: str
    start_ns: int
    end_ns: int
    wall_ns: int
    thread: int | None = None


@value
class LaunchSpan(TimedRecord):
    """One krn launch, copy or memset on the host clock: the span whose external correlation id its records carry.

    name: the kernel, or the copy's label. target: the krn target it runs on. stream: the identity of the krn Stream
        that issued it, whose native CUPTI id is `stream_id`. kind: a kernel, a copy's direction, or a memset. nbytes:
        the bytes a copy or memset moves, 0 for a kernel. internal: krn issued it for its own bookkeeping (a failure
        readback, a workspace clear), not for the caller's work, so a report folds it into `launch`, the kernel it
        serves. region: the span path open on the enqueuing thread, which the joined records inherit. failed: the body
        raised, so the launch may have enqueued nothing and a missing record is expected. local_bytes and occupancy_pct:
        the launched function's spill bytes per thread and its theoretical occupancy at this launch's geometry, None
        where the driver was not asked.
    """

    name: str = ""
    target: str = ""
    stream: int = 0
    kind: SpanKind = SpanKind.KERNEL
    nbytes: int = 0
    start_ns: int = 0
    end_ns: int = 0
    internal: bool = False
    launch: str = ""
    region: str = ""
    failed: bool = False
    local_bytes: int | None = None
    occupancy_pct: float | None = None


@value
class FunctionFacts:
    """What the driver reports for a launched function at one launch geometry; see `LaunchSpan`."""

    local_bytes: int
    occupancy_pct: float


@value
class Joined:
    """The device records of one session, each joined to the launch span that issued it where a span is retained.

    records: every record in order; a joined record carries its span's target, stream and region.
    unjoined: records whose span an eviction dropped, counted rather than raised.
    spanless: spans that no record names; whether that is a gap depends on the activity kinds the session asked for.
    foreign: records with external id 0, work krn did not launch (torch in the same process); counted, never raised.
    """

    records: tuple[DeviceTrace, ...]
    unjoined: int = 0
    spanless: tuple[LaunchSpan, ...] = ()
    foreign: int = 0


_COPY_LABEL = {SpanKind.H2D: "HtoD", SpanKind.D2H: "DtoH", SpanKind.D2D: "DtoD"}


def join_launches(records: Iterable[DeviceTrace], spans: Iterable[LaunchSpan], *, dropped_spans: int = 0) -> Joined:
    """Pair each device record with the launch or copy span of its external id, keeping record order.

    A record with no external id ran outside krn's launches: it is counted as foreign and kept unjoined. A record
    whose span is missing counts as unjoined when `dropped_spans` evicted spans and its id precedes every retained one
    (evictions take the oldest), and is refused otherwise: a miss no drop explains is a lost measurement. A span of
    another kind
    than the record (a kernel on a copy span, a copy in the other direction, a memset on a kernel span) is refused too.
    Clocks are not compared here, since a timeline checks its own calibration.
    """
    by_id: dict[int, LaunchSpan] = {}
    for span in spans:
        if not span.external_id:
            raise ValueError("a launch span has no external correlation id")
        if span.external_id in by_id:
            raise ValueError(f"external correlation id {span.external_id} names two launch spans")
        by_id[span.external_id] = span
    earliest = min(by_id, default=math.inf)
    joined: list[DeviceTrace] = []
    named: set[int] = set()
    unjoined = foreign = 0
    for record in records:
        if not record.external_id:
            foreign += 1
            joined.append(record)
            continue
        named.add(record.external_id)
        span = by_id.get(record.external_id)
        if span is None:
            if not dropped_spans or record.external_id > earliest:
                raise ValueError(f"device record with external id {record.external_id} has no launch span")
            unjoined += 1
            joined.append(record)
            continue
        if not _issued_by(record, span):
            raise ValueError(
                f"device record {type(record).__name__} with external id {record.external_id} cannot join a "
                f"{span.kind} span"
            )
        placed = replace(
            record,
            target=span.target,
            stream=span.stream,
            region=span.region,
            internal=span.internal,
            launch=span.launch,
        )
        if isinstance(placed, KernelTrace):
            placed = replace(placed, local_bytes=span.local_bytes, occupancy_pct=span.occupancy_pct)
        joined.append(placed)
    spanless = tuple(span for external_id, span in by_id.items() if external_id not in named)
    return Joined(records=tuple(joined), unjoined=unjoined, spanless=spanless, foreign=foreign)


def _issued_by(record: TimedRecord, span: LaunchSpan) -> bool:
    """Whether the span's issue can have produced the record: a kernel on a kernel span, a copy in its direction, a
    memset on a memset span."""
    if isinstance(record, KernelTrace):
        return span.kind is SpanKind.KERNEL
    if isinstance(record, MemsetTrace):
        return span.kind is SpanKind.MEMSET
    return isinstance(record, MemcpyTrace) and _COPY_LABEL.get(span.kind) == record.kind


class TraceCollector:
    """No-op deep-trace collector; a vendor backend overrides it to gather records.

    Enter starts collection and exit drains it; the profiler bins the device-clock records into
    regions afterwards.
    """

    @property
    def device_index(self) -> int:
        """Return the captured CUDA-visible ordinal, not a physical NVML index."""
        raise RuntimeError("this collector has no synchronized CUDA device")

    def __enter__(self) -> TraceCollector:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def activities(self) -> list[ActivityRecord]:
        """Generic timed records for the enabled non-kernel/memcpy activity kinds."""
        return []

    def checkpoint(self, activities: Activity) -> tuple[int, int]:
        """Drain one context; return its delivered-record and lifetime-loss counters.

        The requested kinds must actually be enabled; a collector without windows refuses.
        """
        raise RuntimeError("synchronized activity windows are unavailable on this backend")

    def dropped(self) -> int:
        """Number of native records discarded by a bounded capture buffer."""
        return 0

    def fit(self) -> ClockFit | None:
        """The fit from this collector's device clock to the host clock, None while it has none."""
        return None

    def flush(self) -> None:
        """Deliver buffered records, without clearing, so reads see them."""

    def kernels(self, *, since: int | None = None, until: int | None = None) -> list[KernelTrace]:
        return []

    def memcpys(self, *, since: int | None = None, until: int | None = None) -> list[MemcpyTrace]:
        return []

    def memsets(self, *, since: int | None = None, until: int | None = None) -> list[MemsetTrace]:
        return []

    def native_stream(self, handle: int) -> int | None:
        """The native stream id of a backend stream handle, None when the backend keeps no native ids."""
        return None

    def reset(self) -> None:
        """Drain and discard collected records, starting a fresh measurement window."""

    def stop(self) -> None:
        """Drain and stop collection (a single device sync happens here)."""


def busy_runs(spans: Iterable[tuple[int, int, str]]) -> list[tuple[int, int, str, str]]:
    """The union of half-open `(start_ns, end_ns, name)` spans as busy runs, empty spans dropped.

    A run is `(start_ns, end_ns, first, last)`: the span that began it and the one that reached
    its end, which name the two sides of the gap beside it.
    """
    runs: list[tuple[int, int, str, str]] = []
    for start, end, name in sorted(span for span in spans if span[1] > span[0]):
        if not runs or start > runs[-1][1]:
            runs.append((start, end, name, name))
        elif end > runs[-1][1]:
            runs[-1] = (runs[-1][0], end, runs[-1][2], name)
    return runs


def region_walls(windows: Iterable[RegionWindow]) -> dict[str, int]:
    """Wall time per region name, counting each occurrence of a name on one clock at most once in time.

    Occurrences are taken in start order; one that starts before the last counted occurrence ends is a
    nested or overlapping re-entry of that time and adds nothing. Disjoint occurrences add.
    """
    walls: Counter[str] = Counter()
    covered: dict[tuple[str, str], int] = {}
    for window in sorted(windows, key=lambda w: (w.clock, w.name, w.start_ns, -w.end_ns)):
        key = window.clock, window.name
        if window.start_ns < covered.get(key, -math.inf):
            continue
        walls[window.name] += window.wall_ns
        covered[key] = window.end_ns
    return dict(walls)


def busy_ns(spans: Iterable[tuple[int, int]]) -> int:
    """How long the device was busy: the union of the half-open `(start_ns, end_ns)` spans.

    A share against wall must divide this, never a summed duration. A sum counts concurrent or
    nested work (two streams, a copy under a kernel, a launching call beside its kernel) once
    per record, which answers how much WORK was done. The factor is structural, not
    statistical: reproducibility's `recovery_cost` read device shares of 1.908 and 1.860 of its
    own wall from a sum, and its 2026-08-29 referee reproduced that at ten launches.
    """
    runs = busy_runs((start, end, "") for start, end in spans)
    return sum(end - start for start, end, _, _ in runs)


def common_clock(clocks: Iterable[str], fit: ClockFit | None = None) -> None:
    """Refuse a timeline that mixes clock domains with no recorded transform between them.

    A SESSION domain joins the host clock only through its ClockFit, so that pair needs one.
    """
    names = {clock for clock in clocks if clock != UNPOSITIONED}
    if len(names) <= 1 or (names == {HOST_CLOCK, SESSION_CLOCK} and fit is not None):
        return
    scopes = ", ".join(f"{name} ({scope_of(name)})" for name in sorted(names))
    if names == {HOST_CLOCK, SESSION_CLOCK}:
        raise TargetError(
            "combined timeline",
            scopes,
            "the session clock reaches the host clock only through its ClockFit, which this timeline lacks",
            "profile with the ClockFit the session fitted, or profile one target at a time",
        )
    raise TargetError(
        "combined timeline",
        scopes,
        "these clock domains have no calibrated synchronization transform",
        "profile one target at a time or inspect the separate Perfetto processes",
    )


@value
class HotKernel:
    """A kernel name's share of total kernel time."""

    name: str
    calls: int
    total_ns: int
    avg_ns: float
    share_pct: float
    folded: int = 0  # how many of the calls are krn's own internal records folded into this launch


@value
class HotRegion:
    """A region's share of total kernel time (kernels binned by timestamp)."""

    name: str
    kernel_count: int
    kernel_ns: int
    wall_ns: int
    share_pct: float


@value
class BottleneckReport:
    """Where GPU time goes: compute-vs-copy split, hot regions and hot kernels.

    total_kernel_ns/total_memcpy_ns/total_memset_ns: summed WORK time of the caller's records, one entry per traced
        record. Krn's internal records are not the caller's copies: they are folded into their launch (`folded_records`,
        `folded_ns`, and each hot kernel's `folded`), so they add to that launch's cost and to no copy.
    device_busy_ns: CLOCK time busy with any of them (see `busy_ns`), the only one of the three a share against wall
        may divide.
    """

    total_kernel_ns: int
    total_memcpy_ns: int
    total_memcpy_bytes: int
    device_busy_ns: int
    compute_pct: float
    memcpy_pct: float
    hot_regions: tuple[HotRegion, ...]
    hot_kernels: tuple[HotKernel, ...]
    total_memset_ns: int = 0
    memset_pct: float = 0.0
    folded_records: int = 0
    folded_ns: int = 0

    @classmethod
    def from_traces(
        cls,
        windows: Sequence[RegionWindow],
        kernels: Sequence[KernelTrace],
        memcpys: Sequence[MemcpyTrace],
        top: int = 10,
        *,
        memsets: Sequence[MemsetTrace] = (),
        fit: ClockFit | None = None,
    ) -> BottleneckReport:
        """Bin kernels into region windows by start timestamp and rank the hot spots.

        fit: maps SESSION records onto the host clock first, so they bin against host windows; without one they keep
            their own clock and bin against windows on it.
        """
        common_clock((span.clock for span in (*kernels, *memcpys, *memsets)), fit)
        internal = [record for record in (*memcpys, *memsets) if record.internal]
        callers_copies = [m for m in memcpys if not m.internal]
        callers_sets = [s for s in memsets if not s.internal]
        total_kernel = sum(_duration(k, fit) for k in kernels)
        total_memcpy = sum(_duration(m, fit) for m in callers_copies)
        total_memset = sum(_duration(s, fit) for s in callers_sets)
        folded_ns = sum(_duration(r, fit) for r in internal)
        denom = total_kernel + total_memcpy + total_memset or 1
        share = total_kernel + folded_ns or 1
        walls = region_walls(windows)
        folded_calls = Counter(record.launch for record in internal)
        by_region = ((cls._region_named(k, windows, fit), _duration(k, fit)) for k in kernels)
        by_kernel = [
            *((k.name, _duration(k, fit)) for k in kernels),
            *((record.launch, _duration(record, fit)) for record in internal),
        ]
        timed = (*(k for k in kernels if k.positioned), *memcpys, *memsets)
        return cls(
            total_kernel_ns=total_kernel,
            total_memcpy_ns=total_memcpy,
            total_memcpy_bytes=sum(m.bytes_moved for m in callers_copies),
            total_memset_ns=total_memset,
            device_busy_ns=busy_ns([(on_host(r, r.start_ns, fit), on_host(r, r.end_ns, fit)) for r in timed]),
            compute_pct=100.0 * total_kernel / denom,
            memcpy_pct=100.0 * total_memcpy / denom,
            memset_pct=100.0 * total_memset / denom,
            folded_records=len(internal),
            folded_ns=folded_ns,
            hot_regions=tuple(
                HotRegion(
                    name=name,
                    kernel_count=calls,
                    kernel_ns=ns,
                    wall_ns=walls.get(name, 0),
                    share_pct=100.0 * ns / share,
                )
                for name, calls, ns in cls._hottest(by_region, top)
            ),
            hot_kernels=tuple(
                HotKernel(
                    name=name,
                    calls=calls,
                    total_ns=ns,
                    avg_ns=ns / calls,
                    share_pct=100.0 * ns / share,
                    folded=folded_calls[name],
                )
                for name, calls, ns in cls._hottest(by_kernel, top)
            ),
        )

    @staticmethod
    def _hottest(timed: Iterable[tuple[str, int]], top: int) -> list[tuple[str, int, int]]:
        """`(name, calls, total_ns)` per name, the `top` largest totals first."""
        calls: Counter[str] = Counter()
        nanos: Counter[str] = Counter()
        for name, ns in timed:
            calls[name] += 1
            nanos[name] += ns
        return [(name, calls[name], ns) for name, ns in nanos.most_common(top)]

    @classmethod
    def _region_named(cls, kernel: KernelTrace, windows: Sequence[RegionWindow], fit: ClockFit | None) -> str:
        """The region a kernel is attributed to.

        A joined kernel (one whose launch span names its krn Stream) keeps the region its launch was enqueued in, so an
        asynchronous run after the span closed still counts there. An unjoined one is binned by its timestamp against
        the windows on its clock, and refused when regions were recorded only on other clocks. An event-timed kernel
        has no timestamp to bin.
        """
        if kernel.stream:
            return kernel.region or _OUTSIDE
        if not kernel.positioned:
            return _UNKNOWN_REGION
        clock = clock_on(kernel, fit)
        on_clock = [window for window in windows if window.clock == clock]
        if windows and not on_clock:
            raise TargetError(
                "region binning",
                f"{clock} ({scope_of(clock)})",
                "the regions were recorded on other clock domains, so this kernel cannot be placed in one",
                "join the kernel to its launch span, or profile the regions and the kernels on one clock domain",
            )
        return cls._region_of(on_host(kernel, kernel.start_ns, fit), on_clock)

    @staticmethod
    def _region_of(start_ns: int, windows: Sequence[RegionWindow]) -> str:
        """The narrowest window holding `start_ns`, since nested regions share the outer's.

        A kernel in no window (e.g. work awaited by a `synchronize` outside any region) is
        labeled `(outside regions)`, so unattributed GPU time stays visible.
        """
        best, best_span = _OUTSIDE, None
        for window in windows:
            if not window.start_ns <= start_ns < window.end_ns:
                continue
            span = window.end_ns - window.start_ns
            if best_span is None or span < best_span:
                best, best_span = window.name, span
        return best
