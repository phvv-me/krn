"""The compatibility features a run touched: the names its captures recorded (`krn.compiler.touched`), kept only
where the matrix holds the feature, so a derived id can never add a row the analysis does not know."""

from collections.abc import Iterable


def touched(names: Iterable[str], known: frozenset[str]) -> frozenset[str]:
    return frozenset(names) & known
