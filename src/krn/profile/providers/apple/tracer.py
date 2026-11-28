# Apple annotation and kernel-time backend: `os_signpost` intervals, shown in Instruments, and the GPU time of each
# Metal command buffer a profiled launch submits. The module never imports `os_signpost` at load time, and on a
# free-threaded build with the GIL off the signpost tracer refuses signposts by name instead of importing it.

import sys
import sysconfig
import threading
import time
from contextvars import ContextVar
from typing import TYPE_CHECKING, ClassVar

from ...._internals.dataclass import value
from ....errors import TargetError
from ....hw.platforms import system_key
from ...enums import Activity
from ...trace import HOST_CLOCK, KernelTrace, TraceCollector
from ...tracer import Marker, Tracer, Vendor

if TYPE_CHECKING:
    from Metal import MTLCommandBuffer
    from os_signpost import Signposter

_SUBSYSTEM = "org.krn.profile"
_NANOSECONDS = 1e9
_COMPLETED = 4  # MTLCommandBufferStatusCompleted, the one status whose GPU stamps are read
_FINISHED = frozenset({4, 5})  # completed or faulted: a faulted command buffer's stamps are not read
_CORRELATED: ContextVar[int] = ContextVar("krn_metal_span", default=0)  # the launch span of the submit on this thread
_collector: MetalCollector | None = None  # the collector of the one active profiling session
_COLLECTOR_LOCK = threading.Lock()  # checked and set in one step: a second collector is refused, not swapped in


@value
class Submitted:
    """A command buffer a profiled launch submitted: the span that issued it, the kernel it runs, its geometry, the
    threadgroup memory its pipeline reserves, which a threadgroup pays for whether or not it touches it, and the host
    time of its commit."""

    span: int
    submitted_ns: int
    command: MTLCommandBuffer
    name: str
    grid: tuple[int, int, int]
    threads: int
    shared_bytes: int


class MetalCollector(TraceCollector):
    """Kernel records from the GPU stamps of the command buffers a profiled launch submitted. A stamp reads the host's
    mach clock, so a record needs no fit. A command buffer still running waits for `flush`, and `stop` waits for all.
    The record list only grows, so a window is a range of it, and `checkpoint` waits for every submitted command buffer
    before it reads the range's end."""

    def __init__(self, kinds: Activity) -> None:
        self._lock = threading.Lock()
        self._kinds = kinds
        self._pending: list[Submitted] = []
        self._kernels: list[KernelTrace] = []

    def __enter__(self) -> MetalCollector:
        global _collector
        with _COLLECTOR_LOCK:
            if _collector is not None:
                raise RuntimeError("only one Metal activity collector may be active in a process; stop the other first")
            _collector = self
        return self

    @property
    def device_index(self) -> int:
        """The one Metal GPU this host's tracer observes, which is the system default device on Apple Silicon."""
        return 0

    def add(self, submitted: Submitted) -> None:
        with self._lock:
            self._pending.append(submitted)

    def checkpoint(self, activities: Activity) -> tuple[int, int]:
        """Wait for every submitted command buffer, then return the record count as the window cursor. A stamp is never
        evicted, so the second value, the loss, is always 0."""
        if activities & ~self._kinds:
            raise RuntimeError("activity window requested kinds not actually enabled")
        with self._lock:
            pending = list(self._pending)
        for submitted in pending:
            submitted.command.waitUntilCompleted()
        self.flush()
        with self._lock:
            return len(self._kernels), 0

    def flush(self) -> None:
        with self._lock:
            finished = [s for s in self._pending if s.command.status() in _FINISHED]
            self._pending = [s for s in self._pending if s.command.status() not in _FINISHED]
            self._kernels.extend(_trace(s) for s in finished if s.command.status() == _COMPLETED)

    def kernels(self, *, since: int | None = None, until: int | None = None) -> list[KernelTrace]:
        """Every kernel record so far, or the records of the window [since, until) when either bound is given."""
        with self._lock:
            end = len(self._kernels) if until is None else until
            first = 0 if since is None else since
            if not 0 <= first <= end <= len(self._kernels):
                raise RuntimeError(f"activity window [{first}, {end}) is outside the {len(self._kernels)} records held")
            return self._kernels[first:end]

    def stop(self) -> None:
        global _collector
        with self._lock:
            for submitted in self._pending:
                submitted.command.waitUntilCompleted()
        self.flush()
        with _COLLECTOR_LOCK:
            if _collector is self:
                _collector = None


def signpost_refusal() -> TargetError | None:
    """Why os-signpost cannot annotate this process, or None when it can. Importing `os_signpost` re-enables the GIL on
    a free-threaded build, and krn keeps the GIL off there, so the tracer refuses by name instead of importing it. With
    PYTHON_GIL=1 the GIL is on already, and the import is harmless."""
    if sysconfig.get_config_var("Py_GIL_DISABLED") and not sys._is_gil_enabled():
        return TargetError(
            "os-signpost ranges",
            "Apple",
            "importing os-signpost re-enables the GIL on this free-threaded build, which krn keeps off",
            "run a GIL build of Python, or set PYTHON_GIL=1 to keep the GIL on knowingly; "
            "Metal kernel time needs neither",
        )
    return None


def _signposter_class() -> type[Signposter] | None:
    """The `os_signpost` class, or None where it is not installed. Imported when a tracer is made, not with this module:
    every Metal launch loads this module, and os-signpost is not free-threaded, so its import re-enables the GIL."""
    try:
        from os_signpost import Signposter
    except ImportError:
        return None
    return Signposter


class SignpostTracer(Tracer):
    """`os_signpost` intervals for annotations, and Metal kernel time for the launches a profiling session submits."""

    vendor: ClassVar[Vendor] = Vendor.APPLE
    label: ClassVar[str] = "signpost"
    activity_gap: ClassVar[str] = "the Metal kernel timer needs macOS, so no kernel time is recorded on this host"

    @classmethod
    def is_available(cls) -> bool:
        return system_key() == "Darwin"

    def __init__(self) -> None:
        signposter = None if signpost_refusal() is not None else _signposter_class()
        self._signposter = None if signposter is None else signposter(_SUBSYSTEM, signposter.Category.PointsOfInterest)

    def _open(self, kinds: Activity) -> TraceCollector:
        return MetalCollector(kinds)

    def correlate(self, span: int) -> Marker:
        """Tag the command buffers submitted until the returned operation runs with the launch span `span`."""
        token = _CORRELATED.set(span)
        return lambda: _CORRELATED.reset(token)

    def supported(self) -> Activity:
        return Activity.KERNEL if self.is_available() else Activity(0)

    def require_markers(self) -> None:
        """Raise the named refusal when this tracer cannot open a signpost range; a session drops markers or stops."""
        if self._signposter is None:
            raise self._unavailable()

    def start(self, name: str) -> Marker:
        """Open a correlatable signpost interval and return its exact closer."""
        if self._signposter is None:
            raise self._unavailable()
        close = self._signposter.begin_interval(name)
        return lambda: close(None)

    def _unavailable(self) -> TargetError:
        """The named refusal of signposts: the free-threaded refusal, else the package is not installed."""
        return signpost_refusal() or TargetError(
            "os_signpost ranges",
            "Apple",
            "os-signpost is unavailable",
            'install "krn[perf]"; runtime Metal timings need no extra',
        )


def is_observing() -> bool:
    """Whether a profiling session collects the command buffers launches submit, each timed alone."""
    return _collector is not None


def observe(command: MTLCommandBuffer, name: str, grid: tuple[int, int, int], threads: int, shared_bytes: int) -> None:
    """Hand a submitted command buffer to the active collector, under this thread's launch span."""
    span = _CORRELATED.get()
    if span and _collector is not None:
        _collector.add(
            Submitted(
                span=span,
                submitted_ns=time.perf_counter_ns(),
                command=command,
                name=name,
                grid=grid,
                threads=threads,
                shared_bytes=shared_bytes,
            )
        )


def _trace(submitted: Submitted) -> KernelTrace:
    """The kernel record of a completed command buffer, in host nanoseconds, joined to its span by external id."""
    x, y, z = submitted.grid
    return KernelTrace(
        name=submitted.name,
        start_ns=round(submitted.command.GPUStartTime() * _NANOSECONDS),
        end_ns=round(submitted.command.GPUEndTime() * _NANOSECONDS),
        grid=f"{x}x{y}x{z}",
        block=f"{submitted.threads}x1x1",
        static_shared_mem=submitted.shared_bytes,
        submitted_ns=submitted.submitted_ns,
        external_id=submitted.span,
        clock=HOST_CLOCK,
    )
