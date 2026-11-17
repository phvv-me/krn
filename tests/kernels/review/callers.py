"""A kernel that reaches a refused operation through a relative import."""

from krn import Vector, kernel
from krn import types as T

from .bodies import refused_op


@kernel
def entry_relative(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = refused_op(x[0])
