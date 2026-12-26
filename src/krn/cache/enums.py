from enum import StrEnum, auto


class Tier(StrEnum):
    """Where a cache keeps what it holds: files between processes, or the memory of one device."""

    DISK = auto()
    DEVICE = auto()
