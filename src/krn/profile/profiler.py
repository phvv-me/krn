import cProfile
import math
import sys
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
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from itertools import count, islice
from pathlib import Path
from threading import RLock
from types import TracebackType
from typing import Literal

from .. import tracing
from ..errors import TargetError
from ..hw.devices.base import Adapter
from ..hw.enums import DeviceKind, Vendor
from ..hw.system import System
from ..runtime.api import Device
from . import launches
from .enums import Activity as NativeActivity
from .enums import SpanKind
from .exceptions import FeatureUnavailable, MissingPermission, PermissionRefusal
from .recording import DeviceSampler, SpanRecorder
from .result import DeviceEvidence, Profile
from .result.models import RegionSummary
from .session import Collection, Feature
from .spans import Span, activate, active, deactivate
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
_PACKAGE = f"{Path(__file__).parent}/"
_SPAN_IDS = count(1)
_ACTIVITY_OF = {
    SpanKind.KERNEL: NativeActivity.KERNEL,
    SpanKind.H2D: NativeActivity.MEMCPY,
    SpanKind.D2H: NativeActivity.MEMCPY,
    SpanKind.D2D: NativeActivity.MEMCPY,
    SpanKind.MEMSET: NativeActivity.MEMSET,
}


class Profiler:
    """Collect selected evidence through one bounded profiling session."""

    Feature = Feature
    Activity = NativeActivity

    active: bool
    activity_gap: str
    collection: Collection
    collector: TraceCollector
    dropped_launch_spans: int
    gpus: Sequence[Adapter]
    _infer_features: bool
    sampler: DeviceSampler
    spans: SpanRecorder
    _activity: bool = False
    _markers: bool = False

    @classmethod
    def capture[Answer](
        cls,
        work: Callable[[], Answer],
        *,
        activities: NativeActivity = NativeActivity.KERNEL,
        device: Device | None = None,
        device_index: int | None = None,
    ) -> tuple[Answer, Profile]:
        """Capture native activity on the active session or current GPU."""
        if device is not None and device_index is not None:
            raise ValueError("choose a device or a device_index")
        if not activities or activities & ~NativeActivity.DEFAULT:
            raise ValueError("synchronized windows currently support kernels and memory copies")
        owner = active()
        if owner is not None:
            if not isinstance(owner, cls):
                raise RuntimeError("the active span owner cannot provide native activity windows")
            if device is not None and owner.device is not None and device is not owner.device:
                raise RuntimeError("activity window requested a different device")
            index = (device.ordinal or 0) if device is not None else device_index
            if index is not None and owner.collection.device_index != index:
                raise RuntimeError("activity window requested a different device index")
            return owner.capture_window(work, activities)
        if device is None and device_index is None:
            device = Device.current()
        with cls(
            device, features=Feature.SPANS | Feature.ACTIVITY, activities=activities, device_index=device_index or 0
        ) as owner:
            return owner.capture_window(work, activities)

    @staticmethod
    def current() -> Profiler | None:
        """Inspect the live profiling session without starting a collector."""
        return active()

    @classmethod
    def auto(cls, device: Device | None = None) -> Profiler:
        """Time this GPU and include native kernels when its provider supports them."""
        session = cls(Device.current() if device is None else device, features=Feature.SPANS | Feature.ACTIVITY)
        session._infer_features = True
        return session

    @classmethod
    def for_trace(cls, request: bool | Literal["auto"] | Feature | Profiler) -> Profiler:
        """Resolve a trace request against the current GPU without probing other adapters."""
        if isinstance(request, cls):
            return request
        if request is not True and request != "auto" and not isinstance(request, Feature):
            raise TypeError("profile expects True, 'auto', a profiling feature or a krn Profiler")
        wanted = Feature.SPANS | request if isinstance(request, Feature) else Feature.SPANS
        owner = active()
        if owner is None:
            return cls.auto() if request == "auto" else cls(Device.current(), features=wanted)
        if owner.device is None or owner.device is not Device.current():
            raise RuntimeError("nested GPU profiling requires the same device as the active session")
        missing = wanted & ~owner.collection.features
        if missing:
            raise RuntimeError(f"enable {missing} on the outer profiler before starting a nested trace")
        return owner

    @classmethod
    def under(cls, collection: Collection, *, gpus: Sequence[Adapter] = ()) -> Profiler:
        """Build a profiler from one collection policy, for a caller that holds one already."""
        return cls(
            gpus=gpus,
            features=collection.features,
            activities=collection.activities,
            device_index=collection.device_index,
            sample_interval_ms=collection.sample_interval_ms,
            max_spans=collection.max_spans,
        )

    def __enter__(self) -> Profiler:
        if self.active:
            raise RuntimeError("a Profiler instance cannot be entered twice")
        wanted = self.collection.features
        if wanted & (self.Feature.DEVICE | self.Feature.ACTIVITY | self.Feature.MARKERS):
            if self.device is None and not self.gpus:
                self.gpus = tuple(device for device in System().visible_adapters if device.kind is DeviceKind.GPU)
            self.sampler.gpu = self._selected()
        if wanted & (self.Feature.MARKERS | self.Feature.ACTIVITY):
            self._settle_activity()
        if wanted & self.Feature.DEVICE and self._infer_features:
            self._settle_device()
        if wanted & self.Feature.MARKERS:
            self.spans.tracer.require_markers()
        wanted = self.collection.features
        with ExitStack() as rollback:
            activate(self)
            rollback.callback(deactivate, self)
            self._armed(rollback, wanted)
            self._activity, self._markers = bool(wanted & Feature.ACTIVITY), bool(wanted & Feature.MARKERS)
            launches.session = self if self._activity or self._markers else None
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
            if self.python is not None:
                cleanup.callback(self.python.disable)

    def __init__(
        self,
        device: Device | None = None,
        *,
        gpus: Sequence[Adapter] = (),
        features: Feature | None = None,
        activities: NativeActivity | None = None,
        device_index: int = 0,
        sample_interval_ms: int = 50,
        max_spans: int = _MAX_SPANS,
    ) -> None:
        """A bound GPU defaults to stream timing. An unbound session probes host activity."""
        self.device = device
        self.python: cProfile.Profile | None = None
        if device is not None:
            if gpus or device_index:
                raise ValueError("a runtime device already identifies the adapter and ordinal")
            if device.kind != DeviceKind.GPU:
                raise ValueError("device profiling requires a GPU")
            device_index = device.ordinal or 0
            if features is None and activities is None:
                features = Feature.SPANS
        self._infer_features = features is None and activities is None
        self.activity_gap = ""
        self.collection = Collection(
            features=(Feature.SPANS | Feature.DEVICE | Feature.ACTIVITY) if features is None else features,
            activities=NativeActivity.KERNEL if activities is None else activities,
            device_index=device_index,
            sample_interval_ms=sample_interval_ms,
            max_spans=max_spans,
        )
        self.gpus = tuple(gpus)
        self.active = False
        self.collector = TraceCollector()
        self.sampler = DeviceSampler(interval_ms=self.collection.sample_interval_ms)
        self._call_ids = count(1)
        self._call = ContextVar[int | None]("krn_profile_call", default=None)
        self.spans = SpanRecorder(self.collection, tracer=Tracer(), snapshot=self.sampler.snapshot)
        self.dropped_launch_spans = 0
        self.launch_spans: deque[LaunchSpan] = deque()
        self._launch_lock = RLock()
        self._notices: list[FeatureUnavailable] = []

    def _armed(self, rollback: ExitStack, wanted: Feature) -> None:
        """Start the collectors and the sampler `wanted` asks."""
        gpu = self.sampler.gpu
        if wanted & self.Feature.ACTIVITY:
            kinds = self.collection.activities
            self.collector = rollback.enter_context(self.spans.tracer.collect(kinds))
        if wanted & self.Feature.PYTHON:
            if sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is not None:
                raise RuntimeError("cProfile needs the Python profiler slot, which another tool holds")
            if self.python is None:
                self.python = cProfile.Profile()
            self.python.enable()
            rollback.callback(self.python.disable)
        if wanted & self.Feature.DEVICE and gpu is not None:
            self.sampler.start(self.spans)
            rollback.callback(self.sampler.stop)

    def _settle_activity(self) -> None:
        """Resolve optional activity before any user work runs.

        The wait binds the device to this thread, whose current device is the one a native collector reads."""
        try:
            if self.device is not None:
                self.device.sync()
                self.spans.tracer = Tracer.for_device(self.device)
            else:
                selected = self.sampler.gpu
                vendor = selected.vendor if selected is not None else Vendor.UNKNOWN
                self.spans.tracer = Tracer.detect(present=frozenset({vendor}))
            if self._infer_features:
                self.spans.tracer.require(NativeActivity.KERNEL)
        except TargetError as unavailable:
            if not self._infer_features:
                raise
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

    def _capturable(self, activities: NativeActivity) -> None:
        """Refuse a capture of `activities` this session does not collect on this device."""
        if not self.active or not self.collection.features & Feature.ACTIVITY:
            raise RuntimeError("the active Profiler did not request native activity collection")
        if activities & ~self.collection.activities:
            raise RuntimeError("the active Profiler did not enable the requested activity kinds")
        if self.collector.device_index != self.collection.device_index:
            raise RuntimeError("selected device differs from the actual current CUDA device")

    def _evidence(self, *, records: bool, sampled: bool, unmatched: int) -> DeviceEvidence:
        """Say whether device evidence came back, came back incomplete, or was never asked for."""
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
        if self.device is not None:
            return self.device.adapter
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
        """Checkpoint the shared stream, run `work` once, then retrieve exactly that interval."""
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
        return self.spans.enter(name, call_id=self.current_call)

    def exit(self, token: int, *, wall_ns: int) -> None:
        """Close the span `token` names in `spans`."""
        self.spans.exit(token, wall_ns=wall_ns)

    def runfunc[**P, R](self, func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run one synchronous call in a named host span, reusing this session if open."""
        body = func.func if isinstance(func, partial) else func
        label = getattr(body, "__qualname__", type(body).__qualname__)
        with self.measure(label):
            return func(*args, **kwargs)

    @property
    def current_call(self) -> int | None:
        """Identify the innermost measured call in this context, local to this profiler."""
        return self._call.get()

    @contextmanager
    def measure(self, name: str) -> Generator[int]:
        """Measure host submission and completion separately when bound to a GPU."""
        with nullcontext() if self.active else self:
            call_id = next(self._call_ids)
            with self._call.set(call_id):
                if self.device is None:
                    with Span(name):
                        yield call_id
                    return
                with self._interval(name, self.device):
                    yield call_id

    @contextmanager
    def _interval(self, name: str, device: Device) -> Generator[None]:
        """Read a pair of events on the active stream, without claiming native kernel time."""
        stream = device.launch_stream()
        device.sync()
        token = self.enter(name)
        start = time.perf_counter_ns()
        elapsed = None
        try:
            with Span("submit"):
                first = stream.record() if stream.device_timing else None
                yield
                if device.launch_stream() is not stream:
                    raise RuntimeError("launch stream changed during measurement")
                last = stream.record() if first is not None else None
            with Span("wait"):
                device.sync()
            if first is not None and last is not None:
                interval = last.elapsed_since(first)
                if not math.isfinite(interval) or interval < 0:
                    raise ValueError("invalid stream event interval")
                elapsed = interval
        finally:
            self.spans.exit(token, wall_ns=time.perf_counter_ns() - start, stream_ms=elapsed)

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
                    RegionSummary.from_snaps(
                        item.name, item.wall_ms, item.samples, call_id=item.call_id, stream_ms=item.stream_ms
                    )
                    for item in self.spans.measurements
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
        activity = self._activity
        stream_id = self.spans.tracer.native_stream(native_handle()) if activity else None
        function = facts() if facts is not None and activity else None
        span, started, region = next(_SPAN_IDS), time.perf_counter_ns(), self.spans.path()
        failed = True
        try:
            with ExitStack() as around:
                if activity:
                    around.callback(self.spans.tracer.correlate(span))
                if self._markers:
                    around.callback(self.spans.tracer.start(name))
                yield
            failed = False
        finally:
            invocation = tracing.current_invocation()
            with self._launch_lock:
                self.dropped_launch_spans += _retain(
                    self.launch_spans,
                    LaunchSpan(
                        name=name,
                        schedule_id=invocation.schedule_id if invocation else None,
                        call_id=self.current_call,
                        invocation_path=invocation.path if invocation else (),
                        call_path=tracing.current_path(),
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
                        resident_blocks=None if function is None else function.resident_blocks,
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
        gpu = self.device.adapter if self.device is not None else self.sampler.gpu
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
            arch_key=self.device.target.arch if self.device is not None else gpu.arch_key if gpu is not None else None,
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
