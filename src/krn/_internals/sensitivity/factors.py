"""The execution factors a sensitivity sweep moves one at a time."""

from enum import StrEnum, auto


class Factor(StrEnum):
    """One thing about how a result was produced: how many rows ran together, how the work was tiled, where the
    operands start in memory, which stream launched it, which library computed it, and which target ran it."""

    BATCH = auto()
    TILE = auto()
    ALIGNMENT = auto()
    STREAMS = auto()
    LIBRARY = auto()
    TARGET = auto()
