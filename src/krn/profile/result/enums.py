from enum import StrEnum, auto


class DeviceEvidence(StrEnum):
    """Whether device evidence was sought and found."""

    UNSOUGHT = auto()
    ABSENT = auto()
    COLLECTED = auto()
    INCOMPLETE = auto()
