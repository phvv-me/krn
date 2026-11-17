"""Kernels for the names the public surface exports as working API: the `chunks` loop, the `full` constructor and the
`requires` decorator. Each is launched by a test in tests/integration/test_exports.py."""

from krn import Blocks, Feature, Matrix, Vector, chunks, empty_like, full, items, kernel, requires
from krn import types as T


@kernel
def chunk_plus_one(x: Vector[T.f32]) -> Vector[T.f32]:
    out = empty_like(x)
    for cs in chunks(x.shape[0], 4):
        out[cs] = x[cs] + 1.0
    return out


@kernel
def fill_tile(out: Matrix[T.f32]) -> None:
    out[0:4, 0:4] = full(T.f32, 2.5, 4, 4)


@kernel
def fill_negative_zero(out: Matrix[T.f32]) -> None:
    out[0:2, 0:2] = full(T.f32, -0.0, 2, 2)


@requires(Feature.BULK_COPY)
@kernel
def bulk_copy(x: Vector[T.f32]) -> Vector[T.f32]:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


BLOCKS = Blocks(1)  # one block covers the whole extent, so the chunk and tile launches need no items loop
