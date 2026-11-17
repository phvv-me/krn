"""A kernel whose type parameter is bound by keyword at the call: the local `narrow` takes the element type `A` the call
names, so `A=T.f16` rounds each element to float16 and `A=T.f32` keeps it."""

from krn import Vector, items, kernel
from krn import types as T


@kernel
def round_trip[A: T.Scalar](x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        narrow: A = x[i].to(A)
        out[i] = narrow.to(T.f32)
