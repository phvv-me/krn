"""Annotations that the number sets reject, one per line. Each must be a checker error. pyproject excludes this file
from the gate, so the checkers run on it alone to show the rejections.
"""

from krn import types as T


def _widen[X: T.ℝ](x: X) -> X:
    return x


NOT_NATURAL: T.ℕ = 2.5
NOT_INTEGER: T.ℤ = 2.5
NOT_REAL: T.ℝ = 1j
NOT_COMPLEX: T.ℂ = "one"
F32_NOT_NATURAL: T.ℕ = T.f32(1.0)
COMPLEX_NOT_WIDENED = _widen(1j)
