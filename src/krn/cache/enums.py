"""The enumerations of the cache division."""

from enum import StrEnum, auto


class Tier(StrEnum):
    """Where a cache keeps what it holds: files between processes, host memory, or the memory of one device."""

    DISK = auto()
    HOST = auto()
    DEVICE = auto()
