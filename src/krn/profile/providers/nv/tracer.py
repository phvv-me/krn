# NVIDIA annotation + deep trace: NVTX ranges and the CUPTI Activity collector.

import threading
from typing import ClassVar

from ....errors import TargetError
from ...enums import Activity
from ...trace import TraceCollector
from ...tracer import Marker, Tracer, Vendor
from . import bindings
from .collector import CUPTICollector
from .constants import ACTIVITY, CUPTI_KIND
from .refusal import injected_tool, refusing

_supported_kinds: Activity | None = None
# The kinds CUPTI refused for a cause krn names, each with that cause as the error a request for it raises.
_refused: dict[Activity, TargetError] = {}
_PROBE_LOCK = threading.Lock()  # one probe at a time: it toggles CUPTI's process-wide kinds, and results land together


class NVTXTracer(Tracer):
    """NVTX ranges, plus the CUPTI deep-trace collector."""

    vendor: ClassVar[Vendor] = Vendor.NV
    label: ClassVar[str] = "nvtx"

    @classmethod
    def is_available(cls) -> bool:
        # Either capability is enough: NVTX gives annotation, CUPTI gives deep trace.
        return bindings.has_nvtx or bindings.has_cupti

    @staticmethod
    def _supported() -> Activity:
        """The Activity kinds CUPTI can enable on this device, probed once and cached.

        ``activity_enable`` is the capability gate — it raises ``NotImplementedError`` for a
        kind the device/driver does not implement (e.g. ``MEMORY`` on GB10, or PC sampling
        anywhere in cupti-python). We toggle each candidate on then straight off and keep the
        set that took. Probing runs before any collector registers buffer callbacks, so the
        transient enable/disable cannot drop real records. A kind CUPTI refuses for a cause krn
        names (privileges, another subscriber) is kept in `_refused` with that cause. A tool injected into the process
        holds the activity API before krn, so every kind is refused by its name and nothing is probed or registered.
        """
        global _supported_kinds, _refused
        with _PROBE_LOCK:
            if _supported_kinds is not None:
                return _supported_kinds
            if (injected := injected_tool()) is not None:
                _supported_kinds, _refused = Activity(0), {flag: injected for flag in CUPTI_KIND}
                return _supported_kinds
            api = bindings.cupti
            found = Activity(0)
            refused: dict[Activity, TargetError] = {}
            for flag, enum_name in CUPTI_KIND.items():
                kind = getattr(api.ActivityKind, enum_name)
                try:
                    with refusing(ACTIVITY):
                        api.activity_enable(kind)
                        api.activity_disable(kind)
                except NotImplementedError:
                    continue
                except TargetError as cause:
                    refused[flag] = cause
                    continue
                found |= flag
            _supported_kinds, _refused = found, refused
            return found

    def require(self, kinds: Activity) -> Activity:
        """Raise the named cause for a requested kind CUPTI refused, otherwise require as the base does."""
        self.supported()  # the probe that fills `_refused`
        for flag, cause in _refused.items():
            if flag in kinds:
                raise cause
        return super().require(kinds)

    def _open(self, kinds: Activity) -> TraceCollector:
        return CUPTICollector(kinds)

    def start(self, name: str) -> Marker:
        """Open an overlap-safe process range and return its exact closer."""
        if not bindings.has_nvtx:
            raise TargetError("NVTX ranges", "NVIDIA", "nvtx is unavailable", 'install "krn[perf]"')
        range_id = bindings.nvtx.start_range(name)
        return lambda: bindings.nvtx.end_range(range_id)

    def correlate(self, span: int) -> Marker:
        """Push `span` as the external correlation id of the CUDA calls until the returned operation pops it."""
        api, kind = bindings.cupti, bindings.cupti.ExternalCorrelationKind.CUSTOM0
        with refusing(ACTIVITY):
            api.activity_push_external_correlation_id(kind, span)

        def pop() -> None:
            api.activity_pop_external_correlation_id(kind)

        return pop

    def native_stream(self, handle: int) -> int:
        return CUPTICollector.native_stream(handle)

    def supported(self) -> Activity:
        if not bindings.has_cupti:
            raise TargetError("CUPTI activity", "NVIDIA", "cupti-python is unavailable", 'install "krn[perf]"')
        return NVTXTracer._supported()

    def timestamp(self) -> int:
        return bindings.cupti.get_timestamp() if bindings.has_cupti else super().timestamp()

    def clock(self) -> str:
        return "cupti" if bindings.has_cupti else "host"
