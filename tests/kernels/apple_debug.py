"""Kernels for the Apple debugging and profiling rows: a returning kernel whose launch and output allocation a profile
reports, an unannotated kernel that capture binds from its samples, and the forms the Metal backend refuses by name.
Each refused line carries a marker that its test reads back as the line the refusal must name."""

from krn import Vector, empty_like, grid, items, kernel
from krn import types as T


@kernel
def doubled(x: Vector[T.f32]) -> Vector[T.f32]:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = 2.0 * x[i]
    return out


@kernel
def untyped_hash(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = (x[i] * 3) ^ x[i]
    return out


@kernel
def none_returns_array(x: Vector[T.f32]) -> None:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out  # NONE-RETURN


@kernel
def breaks(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        breakpoint()  # BREAK-LINE
        out[i] = x[i]
