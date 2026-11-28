from ..._internals.dataclass import value
from ..enums import Activity
from .enums import Feature


@value
class Collection:
    """Collection policy retained beside profiling evidence."""

    features: Feature = Feature.DEFAULT
    activities: Activity = Activity.DEFAULT
    device_index: int = 0
    sample_interval_ms: int = 50
    max_spans: int = 100_000
    auto: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.device_index < 0 or self.sample_interval_ms <= 0 or self.max_spans <= 0:
            raise ValueError("device_index must be nonnegative; sample_interval_ms and max_spans must be positive")
