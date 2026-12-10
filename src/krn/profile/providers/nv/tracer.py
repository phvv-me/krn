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
_refused: dict[Activity, TargetError] = {}
_PROBE_LOCK = threading.Lock()


class NVTXTracer(Tracer):
    """NVTX ranges, plus the CUPTI deep-trace collector."""

    vendor: ClassVar[Vendor] = Vendor.NV
    label: ClassVar[str] = "nvtx"

    @classmethod
    def is_available(cls) -> bool:
        return bindings.has_nvtx or bindings.has_cupti

    @staticmethod
    def _supported() -> Activity:
        """The Activity kinds CUPTI can enable on this device, probed once and cached."""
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

    def __init__(self) -> None:
        super().__init__()
        self._streams: dict[int, int] = {}

    def _open(self, kinds: Activity) -> TraceCollector:
        return CUPTICollector(kinds)

    def clock(self) -> str:
        return "cupti" if bindings.has_cupti else "host"

    def correlate(self, span: int) -> Marker:
        """Push `span` as the external correlation id of the CUDA calls until the returned operation pops it."""
        api, kind = bindings.cupti, bindings.cupti.ExternalCorrelationKind.CUSTOM0
        with refusing(ACTIVITY):
            api.activity_push_external_correlation_id(kind, span)

        def pop() -> None:
            api.activity_pop_external_correlation_id(kind)

        return pop

    def native_stream(self, handle: int) -> int:
        """The CUPTI stream id of a CUDA stream handle, read once a session: a stream keeps its id."""
        try:
            return self._streams[handle]
        except KeyError:
            return self._streams.setdefault(handle, CUPTICollector.native_stream(handle))

    def require(self, kinds: Activity) -> Activity:
        """Raise the named cause for a requested kind CUPTI refused, otherwise require as the base does."""
        self.supported()
        for flag, cause in _refused.items():
            if flag in kinds:
                raise cause
        return super().require(kinds)

    def start(self, name: str) -> Marker:
        """Open an overlap-safe process range and return its exact closer."""
        if not bindings.has_nvtx:
            raise TargetError("NVTX ranges", "NVIDIA", "nvtx is unavailable", 'install "krn[perf]"')
        range_id = bindings.nvtx.start_range(name)
        return lambda: bindings.nvtx.end_range(range_id)

    def supported(self) -> Activity:
        if not bindings.has_cupti:
            raise TargetError("CUPTI activity", "NVIDIA", "cupti-python is unavailable", 'install "krn[perf]"')
        return NVTXTracer._supported()

    def timestamp(self) -> int:
        return bindings.cupti.get_timestamp() if bindings.has_cupti else super().timestamp()
