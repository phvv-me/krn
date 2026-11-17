"""Where a count of mismatches came from."""

from enum import StrEnum, auto


class Evidence(StrEnum):
    """OBSERVED counts runs on a target. SYNTHETIC counts an alternate tree that no run produced, which says what a
    model predicts and never how often a target executes."""

    OBSERVED = auto()
    SYNTHETIC = auto()
