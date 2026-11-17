"""Kernels that the printer-agreement tests launch: a fast division, a signed packed average, and the 16-bit packed
lanes that Metal's argument types carry (copy, saturating add and maximum)."""

from krn import Vector, grid, kernel, math
from krn import types as T
from krn.fast import math as fast


@kernel
def fast_div(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = fast.div(a[i], b[i])


@kernel
def signed_average(a: Vector[T.i8x4], b: Vector[T.i8x4], out: Vector[T.i8x4]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = math.avg(a[i], b[i])


@kernel
def copy_lanes(a: Vector[T.i16x2], out: Vector[T.i16x2]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = a[i]


@kernel
def saturating_lanes(a: Vector[T.i16x2], b: Vector[T.i16x2], out: Vector[T.i16x2]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = math.saturating_add(a[i], b[i])


@kernel
def maximum_lanes(a: Vector[T.i16x2], b: Vector[T.i16x2], out: Vector[T.i16x2]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = math.max(a[i], b[i])
