"""How many failures a launch had: the occurrences the device counted, the records it kept, and whether it wrapped."""

from typing import Self

from krn._internals.dataclass import value

from .transport import COUNTER_MAX, FLAG_SATURATED


@value
class FailureCounts:
    """The failures of one launch. observed is None when the count is unreadable; a saturated count is a lower bound."""

    observed: int | None
    retained: int
    saturated: bool

    def __post_init__(self) -> None:
        if self.retained < 0:
            raise ValueError(f"retained failures cannot be negative, not {self.retained}")
        if self.observed is not None and self.observed < self.retained:
            raise ValueError(f"observed {self.observed} is fewer than the {self.retained} retained failures")

    @property
    def lost(self) -> int | None:
        """The failures counted but not retained, None when the count is unknown."""
        return None if self.observed is None else self.observed - self.retained

    @property
    def exact(self) -> bool:
        return self.observed is not None and not self.saturated

    @classmethod
    def from_header(cls, observed_word: int, flags: int, capacity: int) -> Self:
        """The counts a device buffer header holds: its counter word, its flags and the record capacity it was given."""
        saturated = bool(flags & FLAG_SATURATED)
        observed = COUNTER_MAX if saturated else observed_word
        return cls(observed=observed, retained=min(observed, capacity), saturated=saturated)
