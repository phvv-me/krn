"""How a recovery ended: which of the refusal conditions, if any, held."""

from enum import StrEnum, auto


class RecoveryStatus(StrEnum):
    """UNIQUE: one tree in scope reproduces every observed output bit for bit.

    AMBIGUOUS: several trees do, so the observations do not determine the tree.
    NO_MATCH: no tree in scope does.
    OUT_OF_SCOPE: the leaf count is beyond the enumerated model, so no tree was compared.
    """

    UNIQUE = auto()
    AMBIGUOUS = auto()
    NO_MATCH = auto()
    OUT_OF_SCOPE = auto()
