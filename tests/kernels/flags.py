"""Kernels that use the flags comparisons return as numbers, and as flags."""

from krn import Matrix, Vector, block, grid, items, kernel, warp
from krn import types as T


@kernel
def rows(a: Matrix[T.f32]):
    return (a > 0).sum(1)


@kernel
def columns(a: Matrix[T.f32]):
    return (a > 0).sum(0)


@kernel
def by_tile(a: Matrix[T.f32], out: Vector[T.i32]) -> None:
    r, c = block.tile(4, 8)
    out[r] = (a[r, c] > 0).sum(1)


@kernel
def running(a: Matrix[T.f32], out: Matrix[T.i32]) -> None:
    r, c = block.tile(4, 8)
    out[r, c] = (a[r, c] > 0).cumsum(1)


@kernel
def both_in_a_tile(a: Matrix[T.f32], out: Matrix[T.i32]) -> None:
    r, c = block.tile(4, 8)
    out[r, c] = (a[r, c] > 0) + (a[r, c] > 1)


@kernel
def by_block(a: Vector[T.f32], out: Vector[T.i32]) -> None:
    total = block.sum(a[grid.thread_rank()] > 0)
    if block.thread_rank() == 0:
        out[0] = total


@kernel
def by_warp(a: Vector[T.f32], out: Vector[T.i32]) -> None:
    total = warp.sum(T.u1(a[grid.thread_rank()] > 0))
    if block.thread_rank() == 0:
        out[0] = total


@kernel
def beside[N: T.R](a: Vector[T.f32], n: Vector[N], out: Matrix[N]) -> None:
    """A flag added to, taken from and times a number of another type, and counted in that type."""
    for i in items(a):
        flag, total = a[i] > 0, N(0)
        for _ in range(3):
            total += flag
        out[0, i] = n[i] + flag
        out[1, i] = n[i] - flag
        out[2, i] = flag * n[i]
        out[3, i] = total


@kernel
def alone(a: Vector[T.f32], b: Vector[T.f32], out: Matrix[T.i32]) -> None:
    """Two flags, and a flag beside a literal: every result is an i32, as Python's `bool` gives an `int`."""
    for i in items(a):
        p, q = a[i] > 0, b[i] > 0
        out[0, i] = p + q
        out[1, i] = p - q
        out[2, i] = -p
        out[3, i] = p + 1
        out[4, i] = p << 3
        out[5, i] = 7 % (q + 2)
