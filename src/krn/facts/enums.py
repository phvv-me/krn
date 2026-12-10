from enum import StrEnum, auto


class Provenance(StrEnum):
    """Where a fact about a compute comes from: the vendor's documentation, a measurement that recovered it, or
    neither."""

    DOCUMENTED = auto()
    RECOVERED = auto()
    UNKNOWN = auto()
