import threading
import time
import warnings
from collections import deque
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Sequence,
)
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import count, islice
from pathlib import Path
from threading import RLock
from types import TracebackType

from ..errors import TargetError
from ..hw.devices.base import Adapter
from ..hw.enums import DeviceKind, Vendor
from ..hw.system import System
from . import launches
from .bottleneck import annotate
from .bottleneck.owned import module_codes
from .enums import Activity as NativeActivity
from .enums import SpanKind
from .exceptions import FeatureUnavailable, MissingPermission, PermissionRefusal
from .providers.cpu import perf
from .recording import DeviceSampler, SpanRecorder
from .result import DeviceEvidence, Profile
from .result.models import RegionSummary
from .session import Collection, Feature
from .spans import activate, active, deactivate
from .trace import (
    HOST_CLOCK,
    ClockFit,
    FunctionFacts,
    KernelTrace,
    LaunchSpan,
    MemcpyTrace,
    MemsetTrace,
    RegionWindow,
    TraceCollector,
    join_launches,
)
from .tracer import Tracer

_MAX_SPANS = 100_000
_PACKAGE = f"{Path(__file__).parent}/"  # a notice names the caller's line, skipping the frames of the profile package
_SPAN_IDS = count(1)  # the external correlation id of each launch span, never 0 so that no record reads as untagged
_ACTIVITY_OF = {
    SpanKind.KERNEL: NativeActivity.KERNEL,
    SpanKind.H2D: NativeActivity.MEMCPY,
    SpanKind.D2H: NativeActivity.MEMCPY,
    SpanKind.D2D: NativeActivity.MEMCPY,
    SpanKind.MEMSET: NativeActivity.MEMSET,
}


class Profiler:
    """Collect selected evidence through one bounded profiling session.

    `span` annotations stay dormant until this context is active, then open and close in
    `spans`, while `sampler` reads the selected device. `features` controls what may be
    collected; the resulting `Profile` holds only evidence actually observed.

    Span hooks never fail a launch: outside an active session `marked` only executes the launch.
    """

    # A plain alias: a PEP 695 `type` is a TypeAliasType, which would not forward `Profiler.Feature.SPANS`.
    Feature = Feature
    Activity = NativeActivity

    active: bool
    activity_gap: str
    auto_on: bool
    collection: Collection
    collector: TraceCollector
    dropped_launch_spans: int
    gpus: Sequence[Adapter]
    host_kinds: bool
    sampler: DeviceSampler
    spans: SpanRecorder

    @classmethod
    def capture[Answer](
        cls,
        work: Callable[[], Answer],
        *,
        activities: NativeActivity = NativeActivity.KERNEL,
        device_index: int = 0,
    ) -> tuple[Answer, Profile]:
        """Run once inside a synchronized, single-context native activity window.

        Reuses the active activity owner or opens one; nested windows are views of its records,
        never new subscribers or additions to its physical totals. All CUDA streams in the
        current context are synchronized, and CUDA must be issued serially from one host
        thread: unrelated concurrent CUDA work is not attributed. The active owner's ACTIVITY
        feature decides whether the window collects; a window opened here always has it.
        """
        if not activities or activities & ~NativeActivity.DEFAULT:
            raise ValueError("synchronized windows currently support kernels and memory copies")
        owner = active()
        if owner is not None:
            if not isinstance(owner, cls):
                raise RuntimeError("the active span owner cannot provide native activity windows")
            if owner.collection.device_index != device_index:
                raise RuntimeError("activity window requested a different CUDA-visible device")
            return owner.capture_window(work, activities)
        with cls(features=Feature.SPANS | Feature.ACTIVITY, activities=activities, device_index=device_index) as owner:
            return owner.capture_window(work, activities)

    @classmethod
    def under(cls, collection: Collection, *, gpus: Sequence[Adapter] = ()) -> Profiler:
        """Build a profiler from one collection policy, for a caller that holds one already.

        The constructor takes the choices flat for a one-line caller; a study hands the value
        over rather than risk unpacking it differently next time.
        """
        return cls(
            gpus=gpus,
            features=collection.features,
            activities=collection.activities,
            device_index=collection.device_index,
            sample_interval_ms=collection.sample_interval_ms,
            max_spans=collection.max_spans,
            auto=collection.auto,
        )

    def __enter__(self) -> Profiler:
        if self.active:
            raise RuntimeError("a Profiler instance cannot be entered twice")
        wanted = self.collection.features
        if wanted & (self.Feature.DEVICE | self.Feature.ACTIVITY | self.Feature.MARKERS | self.Feature.COUNTERS):
            # Handed no probe, discover the host's own cards rather than collecting nothing.
            self.gpus = self.gpus or tuple(
                device for device in System.detect().visible_adapters if device.kind is DeviceKind.GPU
            )
            self.sampler.gpu = self._selected()
        if wanted & (self.Feature.MARKERS | self.Feature.ACTIVITY):
            selected = self.sampler.gpu
            present = (
                frozenset({selected.vendor})
                if selected is not None
                else (frozenset(gpu.vendor for gpu in self.gpus) or frozenset({Vendor.UNKNOWN}))
            )
            self.spans.tracer = Tracer.detect(present=present)
        if wanted & self.Feature.ACTIVITY and self.host_kinds:
            self._settle_host_kinds()
        if wanted & self.Feature.DEVICE and self.host_kinds:
            self._settle_device()
        if wanted & self.Feature.MARKERS:
            self.spans.tracer.require_markers()
        wanted = self.collection.features
        with ExitStack() as rollback:
            activate(self)
            rollback.callback(deactivate, self)
            self._armed(rollback, wanted)
            launches.session = self if wanted & (Feature.ACTIVITY | Feature.MARKERS) else None
            rollback.callback(setattr, launches, "session", None)
            for notice in self._notices:
                warnings.warn(notice, skip_file_prefixes=(_PACKAGE,))
            self.active = True
            rollback.pop_all()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "active", False)
            cleanup.callback(self._stop_collector)
            cleanup.callback(self.sampler.stop)
            cleanup.callback(deactivate, self)
            cleanup.callback(setattr, launches, "session", None)
            if self.auto_on:
                cleanup.callback(annotate.disable_auto)
                self.auto_on = False

    def __init__(
        self,
        *,
        gpus: Sequence[Adapter] = (),
        features: Feature | None = None,
        activities: NativeActivity | None = None,
        device_index: int = 0,
        sample_interval_ms: int = 50,
        max_spans: int = _MAX_SPANS,
        auto: Sequence[str] = (),
    ) -> None:
        """With neither `features` nor `activities` named, the session asks for the device activity its host's native
        collector gathers (KERNEL), and records it unavailable with its reason where the host has no usable collector.
        A default session that a host refuses a feature warns FeatureUnavailable once and runs without it. A named
        feature or kind is a request: a host that cannot serve it raises TargetError."""
        self.host_kinds = features is None and activities is None
        self.activity_gap = ""
        self.collection = Collection(
            features=(Feature.SPANS | Feature.DEVICE | Feature.ACTIVITY) if features is None else features,
            activities=NativeActivity.KERNEL if activities is None else activities,
            device_index=device_index,
            sample_interval_ms=sample_interval_ms,
            max_spans=max_spans,
            auto=tuple(auto),
        )
        self.gpus = tuple(gpus)
        self.auto_on = False
        self.active = False
        self.collector = TraceCollector()
        self.sampler = DeviceSampler(interval_ms=self.collection.sample_interval_ms)
        self.spans = SpanRecorder(self.collection, tracer=Tracer(), snapshot=self.sampler.snapshot)
        self.dropped_launch_spans = 0
        self.launch_spans: deque[LaunchSpan] = deque()
        self._launch_lock = RLock()
        self._notices: list[FeatureUnavailable] = []

    def _armed(self, rollback: ExitStack, wanted: Feature) -> None:
        """Start the collector, auto-instrumentation and sampler `wanted` asks.

        Each is undone by `rollback` should a later one fail.
        """
        gpu = self.sampler.gpu
        if wanted & self.Feature.COUNTERS:
            self._admit_counters(gpu)
        if wanted & self.Feature.ACTIVITY:
            kinds = self.collection.activities
            self.collector = rollback.enter_context(self.spans.tracer.collect(kinds))
        if self.collection.auto:
            self._auto(self.collection.auto)
            rollback.callback(annotate.disable_auto)
        if wanted & self.Feature.DEVICE and gpu is not None:
            self.sampler.start(self.spans)
            rollback.callback(self.sampler.stop)

    def _settle_host_kinds(self) -> None:
        """Take the kinds the host's native collector gathers, KERNEL where the tracer supports it, for a session that
        named none. A host whose collector is missing, unusable (cupti-python not installed) or refused (another CUPTI
        client holds the activity API) drops ACTIVITY and keeps the tracer's own cause with its remedy, so the spans
        still time the work. A host with a device to profile also warns with that cause."""
        try:
            self.spans.tracer.require(NativeActivity.KERNEL)
        except TargetError as unavailable:
            self.activity_gap = f"{unavailable.reason}; {unavailable.instead}"
            if self.gpus:
                self._notices.append(_notice(unavailable))
            self._adopt(
                replace(
                    self.collection,
                    features=self.collection.features & ~Feature.ACTIVITY,
                    activities=NativeActivity(0),
                )
            )
        else:
            self._adopt(replace(self.collection, activities=NativeActivity.KERNEL))

    def _settle_device(self) -> None:
        """Drop DEVICE from a default session whose device lists no processes, with a notice: the sampler could
        attribute no reading to this process, so the session runs on its spans alone."""
        if (unavailable := self.sampler.unavailable()) is not None:
            self._notices.append(_notice(unavailable))
            self._adopt(replace(self.collection, features=self.collection.features & ~Feature.DEVICE))

    def _adopt(self, collection: Collection) -> None:
        """Make `collection` the policy of this session and of its span recorder, which reads it while it spans."""
        self.collection = collection
        self.spans.collection = collection

    def _admit_counters(self, gpu: Adapter | None) -> None:
        """Refuse hardware counters that would collect nothing: any visible GPU, and a CPU host without a PMU."""
        if gpu is not None:
            raise TargetError(
                "hardware counters",
                gpu.name,
                "no profiler path reads hardware counters yet, so the session would collect nothing",
                "profile with an external hardware counter tool, or drop the COUNTERS feature",
            )
        perf.require_pmu(perf.core_pmus())

    def _auto(self, modules: Sequence[str]) -> None:
        """Enable local events for owned function bodies, leaving explicit spans active.

        Explicit annotations and automatic spans can nest, even with the same label. Named
        generators and coroutines emit active resume segments, not invocation counts.
        """
        annotate.enable_auto(module_codes(modules))
        self.auto_on = True

    def _capturable(self, activities: NativeActivity) -> None:
        """Refuse a capture of `activities` this session does not collect on this device."""
        if not self.active or not self.collection.features & Feature.ACTIVITY:
            raise RuntimeError("the active Profiler did not request native activity collection")
        if activities & ~self.collection.activities:
            raise RuntimeError("the active Profiler did not enable the requested activity kinds")
        if self.collector.device_index != self.collection.device_index:
            raise RuntimeError("selected device differs from the actual current CUDA device")

    def _evidence(self, *, records: bool, sampled: bool, unmatched: int) -> DeviceEvidence:
        """Say whether device evidence came back, came back incomplete, or was never asked for.

        Under ACTIVITY a sampler reading is no measurement: kernels or copies must have come back, and a launch
        span still waiting on its record makes the evidence incomplete.
        """
        activity = bool(self.collection.features & self.Feature.ACTIVITY)
        if activity and unmatched:
            return DeviceEvidence.INCOMPLETE
        if records or (sampled and not activity):
            return DeviceEvidence.COLLECTED
        wanted = self.collection.features & (self.Feature.DEVICE | self.Feature.ACTIVITY)
        return DeviceEvidence.ABSENT if wanted else DeviceEvidence.UNSOUGHT

    def _unmatched(self, spanless: Sequence[LaunchSpan]) -> int:
        """How many spans no record names should have had one: those of an activity kind this session collects, that
        did not fail, since a launch that raised before its enqueue has no record to come."""
        return sum(1 for span in spanless if not span.failed and self.collection.activities & _ACTIVITY_OF[span.kind])

    def _retrieve(
        self, *, since: int, until: int, activities: NativeActivity
    ) -> tuple[tuple[KernelTrace, ...], tuple[MemcpyTrace, ...], tuple[MemsetTrace, ...]]:
        """Return the interval's kernels, copies and memsets, keeping only the kinds `activities` names."""
        kernels = tuple(self.collector.kernels(since=since, until=until))
        memcpys = tuple(self.collector.memcpys(since=since, until=until))
        memsets = tuple(self.collector.memsets(since=since, until=until))
        return (
            kernels if activities & NativeActivity.KERNEL else (),
            memcpys if activities & NativeActivity.MEMCPY else (),
            memsets if activities & NativeActivity.MEMSET else (),
        )

    def _run_checkpointed[Answer](
        self, work: Callable[[], Answer], activities: NativeActivity
    ) -> tuple[Answer, int, int]:
        """Run `work`, then checkpoint the shared stream even when it raises."""
        try:
            answer = work()
        finally:
            until, loss_after = self.collector.checkpoint(activities)
        return answer, until, loss_after

    def _selected(self) -> Adapter | None:
        """Select exactly the requested visible device; never substitute another card."""
        if not self.gpus:
            return None
        index = self.collection.device_index
        try:
            return self.gpus[index]
        except IndexError:
            raise ValueError(f"device_index {index} is outside the {len(self.gpus)} visible devices") from None

    def _stop_collector(self) -> None:
        """Stop the native collector, when this session collected device activity."""
        self.collector.stop()

    def _span_cursor(self) -> int:
        """How many launch spans were ever recorded; retention moves the oldest index, never this one."""
        with self._launch_lock:
            return self.dropped_launch_spans + len(self.launch_spans)

    def _span_window(self, first: int, end: int) -> tuple[LaunchSpan, ...]:
        """The launch spans numbered in [first, end), refused when retention already passed one."""
        with self._launch_lock:
            return _numbered(self.launch_spans, self.dropped_launch_spans, first, end, "launch spans")

    def _host_windows(self, windows: Iterable[RegionWindow], fit: ClockFit | None) -> tuple[RegionWindow, ...]:
        """The windows on the host clock: those on the device clock go through the session's fit, as its records do."""
        device = self.spans.tracer.clock()
        return tuple(
            _placed(window, fit) if fit is not None and window.clock == device else window for window in windows
        )

    def capture_window[Answer](self, work: Callable[[], Answer], activities: NativeActivity) -> tuple[Answer, Profile]:
        """Checkpoint the shared stream, run `work` once, then retrieve exactly that interval.

        The profiler must be entered; `Profiler.capture` opens one when none is active.
        """
        self._capturable(activities)
        since, loss_before = self.collector.checkpoint(activities)
        first_span = self._span_cursor()
        start_ns = self.spans.tracer.timestamp()
        began = time.perf_counter_ns()
        answer, until, loss_after = self._run_checkpointed(work, activities)
        wall_ns = time.perf_counter_ns() - began
        end_ns = self.spans.tracer.timestamp()
        if loss_after != loss_before:
            raise RuntimeError(f"native activity window lost {loss_after - loss_before} records")
        kernels, memcpys, memsets = self._retrieve(since=since, until=until, activities=activities)
        fit = self.collector.fit()
        window = RegionWindow(
            name=getattr(work, "__qualname__", type(work).__qualname__),
            start_ns=start_ns,
            end_ns=end_ns,
            wall_ns=wall_ns,
            clock=self.spans.tracer.clock(),
            thread=threading.get_ident(),
        )
        return answer, self._joined(
            Profile(
                device=self.sampler.gpu.name if self.sampler.gpu is not None else "",
                kernels=kernels,
                memcpys=memcpys,
                memsets=memsets,
                windows=self._host_windows((window,), fit),
                clock_fit=fit,
            ),
            self._span_window(first_span, self._span_cursor()),
        )

    def enter(self, name: str) -> int:
        """Open one span in `spans`, as every active `span` asks through this session."""
        return self.spans.enter(name)

    def exit(self, token: int, *, wall_ns: int) -> None:
        """Close the span `token` names in `spans`."""
        self.spans.exit(token, wall_ns=wall_ns)

    def result(self) -> Profile:
        """Freeze the evidence collected so far into one `Profile`."""
        if self.active:
            self.collector.flush()
        kernels = tuple(self.collector.kernels())
        memcpys = tuple(self.collector.memcpys())
        memsets = tuple(self.collector.memsets())
        activities = tuple(self.collector.activities())
        fit = self.collector.fit()
        used_gpu = self.sampler.evidence or bool(kernels or memcpys or memsets or activities)
        with self._launch_lock:
            spans = tuple(self.launch_spans)
        return self._joined(
            Profile(
                device=self.sampler.label
                if self.sampler.evidence
                else (self.sampler.gpu.name if used_gpu and self.sampler.gpu is not None else ""),
                summaries=tuple(
                    RegionSummary.from_snaps(item.name, item.wall_ms, item.samples) for item in self.spans.measurements
                ),
                windows=self._host_windows(self.spans.windows, fit),
                kernels=kernels,
                memcpys=memcpys,
                memsets=memsets,
                activities=activities,
                dropped_spans=self.spans.dropped,
                dropped_samples=self.spans.dropped_samples,
                dropped_activities=self.collector.dropped(),
                clock_fit=fit,
            ),
            spans,
        )

    @contextmanager
    def marked(
        self,
        name: str,
        target: str,
        stream: int,
        native_handle: Callable[[], int],
        *,
        kind: SpanKind = SpanKind.KERNEL,
        nbytes: int = 0,
        internal: bool = False,
        launch: str = "",
        facts: Callable[[], FunctionFacts] | None = None,
    ) -> Generator[None]:
        """Wrap one native launch, copy or memset in its span. Under ACTIVITY the span's id is the external correlation
        id that its device records carry; under MARKERS an NVTX range named after it encloses the launch.

        stream: the identity of the krn Stream that issues the launch. native_handle: the CUDA stream handle, read only
        under ACTIVITY, where a join needs its CUPTI stream id; a MARKERS session never reads it, since under ncu the
        CUPTI subscription is ncu's. kind and nbytes describe a copy or memset; a kernel keeps the defaults. internal
        marks a span krn issued for itself, and launch names the kernel that span serves, so a report folds it into it.
        facts: the launched function's driver facts, read only under ACTIVITY and only for a kernel. Both reads come
        before the launch, so one that raises refuses the launch with no record to join; the span closes in a finally,
        marked failed when the body raised, so a record that the body's enqueue left still joins.
        """
        activity = bool(self.collection.features & Feature.ACTIVITY)
        stream_id = self.spans.tracer.native_stream(native_handle()) if activity else None
        function = facts() if facts is not None and activity else None
        span, started, region = next(_SPAN_IDS), time.perf_counter_ns(), self.spans.path()
        failed = True
        try:
            with ExitStack() as around:
                if activity:
                    around.callback(self.spans.tracer.correlate(span))
                if self.collection.features & Feature.MARKERS:
                    around.callback(self.spans.tracer.start(name))
                yield
            failed = False
        finally:
            with self._launch_lock:
                self.dropped_launch_spans += _retain(
                    self.launch_spans,
                    LaunchSpan(
                        name=name,
                        target=target,
                        stream=stream,
                        kind=kind,
                        nbytes=nbytes,
                        stream_id=stream_id,
                        external_id=span,
                        start_ns=started,
                        end_ns=time.perf_counter_ns(),
                        clock=HOST_CLOCK,
                        internal=internal,
                        launch=launch,
                        region=region,
                        failed=failed,
                        local_bytes=None if function is None else function.local_bytes,
                        occupancy_pct=None if function is None else function.occupancy_pct,
                    ),
                    self.collection.max_spans,
                )

    def _joined(self, profile: Profile, spans: Sequence[LaunchSpan]) -> Profile:
        """Join the device records of `profile` to their launch spans, then say what its device evidence is worth."""
        joined = join_launches(
            (*profile.kernels, *profile.memcpys, *profile.memsets), spans, dropped_spans=self.dropped_launch_spans
        )
        kernels = tuple(record for record in joined.records if isinstance(record, KernelTrace))
        memcpys = tuple(record for record in joined.records if isinstance(record, MemcpyTrace))
        memsets = tuple(record for record in joined.records if isinstance(record, MemsetTrace))
        unmatched = self._unmatched(joined.spanless)
        gpu = self.sampler.gpu
        return replace(
            profile,
            launch_spans=tuple(spans),
            kernels=kernels,
            memcpys=memcpys,
            memsets=memsets,
            activity_gap=self.activity_gap,
            device=profile.device or (gpu.name if gpu is not None else "cpu"),
            hardware_id=gpu.token if gpu is not None else "",
            device_evidence=self._evidence(
                records=bool(kernels or memcpys or memsets), sampled=self.sampler.evidence, unmatched=unmatched
            ),
            unmatched_spans=unmatched,
            unjoined_records=joined.unjoined,
            foreign_records=joined.foreign,
            peak=gpu.peak if gpu is not None else None,
            coherent=gpu.coherent if gpu is not None else None,
            arch_key=gpu.arch_key if gpu is not None else None,
            compute_units=gpu.limits.compute_units if gpu is not None else None,
            dropped_launch_spans=self.dropped_launch_spans,
        )


def _notice(unavailable: TargetError) -> FeatureUnavailable:
    """The warning that names a refused feature, a MissingPermission when the refusal's cause is a permission."""
    kind = MissingPermission if isinstance(unavailable, PermissionRefusal) else FeatureUnavailable
    return kind(unavailable.feature, unavailable.reason, unavailable.instead)


def _retain[Item](retained: deque[Item], item: Item, limit: int) -> int:
    """Append `item`, evicting the oldest first when `limit` is full, and return how many were evicted: 0 or 1."""
    evicted = int(len(retained) == limit)
    if evicted:
        retained.popleft()
    retained.append(item)
    return evicted


def _numbered[Item](retained: Sequence[Item], dropped: int, first: int, end: int, what: str) -> tuple[Item, ...]:
    """The items numbered in [first, end), where `dropped` evicted items precede `retained`; refused past that."""
    if not dropped <= first <= end <= dropped + len(retained):
        raise RuntimeError(
            f"the {what} window [{first}, {end}) is outside the retained {what}: it was reset, "
            "overwritten, or not yet recorded; increase max_spans"
        )
    return tuple(islice(retained, first - dropped, end - dropped))


def _placed(window: RegionWindow, fit: ClockFit) -> RegionWindow:
    """A window on the device clock, moved onto the host clock through the session's fit."""
    return replace(
        window,
        clock=HOST_CLOCK,
        start_ns=round(fit.to_host(window.start_ns)),
        end_ns=round(fit.to_host(window.end_ns)),
    )
