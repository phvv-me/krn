import krn
from krn import Vector, empty_like, items, kernel
from krn import types as T


@kernel
def exp_of(x: Vector[T.f32]) -> Vector[T.f32]:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = krn.math.exp(x[i])
    return out
