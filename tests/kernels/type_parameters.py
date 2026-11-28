"""A kernel that takes a number type as an argument, `narrow_type: type[A]`: each element rounds to that type, so
f16 rounds it to float16 and f32 keeps it."""

from krn import Vector, items, kernel
from krn import types as T


@kernel
def round_trip_typed[A: T.Scalar](x: Vector[T.f32], out: Vector[T.f32], narrow_type: type[A]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(narrow_type).to(T.f32)
