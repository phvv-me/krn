from enum import StrEnum, auto


class RepeatKind(StrEnum):
    """How a repeat was made; the kinds are summarized apart and never pooled."""

    INTRA_PROCESS = auto()
    FRESH_PROCESS = auto()
    FRESH_COMPILATION = auto()
