from krn import Vector, items, kernel
from krn import types as T


@kernel
def round_trip[A: T.Scalar](x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        narrow: A = x[i].to(A)
        out[i] = narrow.to(T.f32)
