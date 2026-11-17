from typing import ClassVar

from ....errors import TargetError
from ...tracer import Marker, Tracer, Vendor


class CPUTracer(Tracer):
    """CPU ranges use the host clock; a CPU host has no device activity source to collect."""

    vendor: ClassVar[Vendor] = Vendor.UNKNOWN
    label: ClassVar[str] = "cpu"
    activity_gap: ClassVar[str] = "no device activity source until the llvmlite CPU backend exists"

    @classmethod
    def is_available(cls) -> bool:
        return True

    def start(self, name: str) -> Marker:
        raise TargetError(
            "native markers", "CPU", "there is no native CPU range provider", "use Feature.SPANS for host regions"
        )
