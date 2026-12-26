from collections.abc import Callable
from dataclasses import field

from ...._internals.dataclass import value
from .samples import BoundedSamples

_MAXLEN = 4096


@value
class SpanFrame:
    """One live span with a bounded, mutable telemetry buffer whose evictions are counted."""

    name: str
    path: str
    thread: int
    device_start_ns: int
    finish_marker: Callable[[], None] | None
    samples: BoundedSamples = field(default_factory=lambda: BoundedSamples(_MAXLEN))
    call_id: int | None = None
