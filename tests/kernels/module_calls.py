"""Kernels that unpack a module-qualified call which returns a tuple, as `a, b = math.frexp(x)`."""

from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def split(x: Vector[T.f32], mantissa: Vector[T.f32], exponent: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        a, b = math.frexp(x[i])
        mantissa[i] = a
        exponent[i] = b
