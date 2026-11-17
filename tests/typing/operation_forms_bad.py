"""Calls that the operation forms reject, one per line. Each must be a checker error in both checkers. pyproject
excludes this file from the gate, so the checkers run on it alone to show the rejections.
"""

from krn import Tensor, Tile
from krn.math import copysign, tanh
from krn.types import f32


def rejected(t: Tile[f32], m: Tensor[f32]) -> None:
    tanh(1)
    tanh(1.0)
    copysign(t, m)
    copysign(m, t)
