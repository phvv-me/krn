"""Kernels that call the operations of `operation_core`: each reaches a row that takes a default, an aligned row or a
bounded loop, and the ones that call a printed name with declared effects, inside and outside a loop or a branch."""

from krn import Vector, items, kernel
from krn import types as T
from tests.kernels.operation_core import halve_sixteen, join_lanes, scale_by_default, scale_or_double, wrap_by_lanes


@kernel
def entry_default(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = wrap_by_lanes(x[i])


@kernel
def entry_explicit(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = wrap_by_lanes(x[i], divisor=5.0)


@kernel
def entry_scale_default(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = scale_or_double(x[i])


@kernel
def entry_scale_factor(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = scale_or_double(x[i], factor=3.0)


@kernel
def entry_halve(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = halve_sixteen(x[i])


@kernel
def entry_join_divergent(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        if x[i] > 0.0:
            out[i] = join_lanes(x[i])


@kernel
def entry_join_once(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = join_lanes(x[0])


@kernel
def entry_scale_none(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = scale_by_default(x[i], scale=None)
