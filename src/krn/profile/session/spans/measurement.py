from krn._internals.dataclass import value

from ...result.models import ProcessReading


@value
class SpanMeasurement:
    """Completed span data summarized when a result is requested."""

    name: str
    wall_ms: float
    samples: tuple[ProcessReading, ...]
