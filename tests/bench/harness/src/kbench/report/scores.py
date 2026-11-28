"""A version's score over a group of cells of a leaderboard (`board.py`)."""

from .._values import value
from .enums import Regime


@value
class Score:
    """One version over the cells of a device, example, number type and regime.

    `cells` counts the cells it ran of the group's `of`; `slowdown` is its geometric mean slowdown against each cell's
    fastest version, with that slowdown's HDI from `low` to `high`, and `wins` the cells it was decidedly fastest in."""

    device: str
    example: str
    dtype: str
    regime: Regime
    version: str
    cells: int
    of: int
    slowdown: float
    low: float
    high: float
    wins: int
