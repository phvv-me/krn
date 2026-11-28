"""The enumerations more than one report module reads."""

from enum import StrEnum, auto


class Regime(StrEnum):
    """What sets a cell's steady time: dispatch, memory traffic, or unknown where the device has no recorded peak."""

    LAUNCH = auto()
    MEMORY = auto()
    UNKNOWN = auto()
