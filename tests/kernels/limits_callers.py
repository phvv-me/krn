"""A kernel of tests/integration/test_capture_effects.py that reads constants its module imports from a sibling."""

from krn import Vector, items, kernel
from krn import types as T

from .constants import OFFSET, STRIDE


@kernel
def shifted(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * STRIDE + OFFSET
