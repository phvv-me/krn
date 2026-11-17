# Vendor code-annotation backends: named timeline ranges.

import importlib
import time
from typing import TYPE_CHECKING, ClassVar

from patos import Registry

from ..errors import TargetError
from ..hw.enums import Vendor
from .enums import Activity
from .providers import VENDORS
from .trace import TraceCollector

if TYPE_CHECKING:
    from collections.abc import Callable

type Marker = Callable[[], None]


class Tracer(Registry):
    """No-op annotation backend and the registry root for vendor tracers.

    label: short identifier for reports.
    """

    vendor: ClassVar[Vendor] = Vendor.UNKNOWN
    label: ClassVar[str] = "none"
    activity_gap: ClassVar[str] = "this backend has no native activity collector"

    @classmethod
    def detect(cls, *, present: frozenset[Vendor] = frozenset()) -> Tracer:
        """A strategy matching a present vendor, or the documented empty base strategy.

        Missing libraries are reported when their capability is requested.
        """
        for vendor in VENDORS:
            importlib.import_module(f"krn.profile.providers.{vendor}.tracer")
        backends = list(cls.implementations())
        for backend in backends:
            if backend.vendor in present:
                return backend()
        return cls()

    @classmethod
    def is_available(cls) -> bool:
        """Whether this backend's annotation library can be imported here."""
        return False

    def _open(self, kinds: Activity) -> TraceCollector:
        """Build the collector for already-resolved `kinds`."""
        return TraceCollector()

    def require(self, kinds: Activity) -> Activity:
        """Return `kinds` when this backend collects every one, else raise TargetError with the cause and its remedy."""
        supported = self.supported()
        if not supported:
            raise TargetError(
                "activity collection",
                self.label,
                self.activity_gap,
                "profile without ACTIVITY, or on a target whose native collector gathers device activity (CUDA, CUPTI)",
            )
        if missing := kinds & ~supported:
            raise TargetError(
                str(missing),
                self.label,
                f"available activity kinds: {supported}",
                "request only the supported kinds, or profile without ACTIVITY",
            )
        return kinds

    def collect(self, kinds: Activity = Activity.DEFAULT) -> TraceCollector:
        """A deep per-op trace collector for `kinds`, as `require` reconciles them."""
        return self._open(self.require(kinds))

    def start(self, name: str) -> Marker:
        """Open a native range and return the exact operation that closes it; none in the base."""
        return lambda: None

    def require_markers(self) -> None:
        """Raise TargetError with the cause when this backend cannot open a range; the base refuses none."""
        return None

    def correlate(self, span: int) -> Marker:
        """Tag the native calls made until the returned operation runs with the launch span `span`; none in the base."""
        return lambda: None

    def native_stream(self, handle: int) -> int:
        """The native id of a CUDA stream handle, 0 where the tracer has no native ids."""
        return 0

    def supported(self) -> Activity:
        """The kinds this backend can collect here; none in the base, so `collect` refuses.

        Support is device- and driver-specific (consumer GPUs lack some CUPTI kinds), so a
        backend probes the hardware.
        """
        return Activity(0)

    def timestamp(self) -> int:
        """Device-clock nanoseconds for region binning; the host clock in the base."""
        return time.perf_counter_ns()

    def clock(self) -> str:
        return "host"
