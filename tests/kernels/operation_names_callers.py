"""Kernels that use the names of `operation_names`: one binds the operation's name to a local of its own, one calls the
plain function named like a builtin, one calls the operation whose printed name nothing lowers, and one calls the
operation itself."""

from krn import Vector, kernel
from krn import types as T
from tests.kernels.operation_names import fma, printed_fam, shadowed


@kernel
def fallback(v: T.f32) -> T.f32:
    return v * 100.0


@kernel
def entry_shadow(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    shadowed = fallback
    out[0] = shadowed(x[0])


@kernel
def entry_operation(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = shadowed(x[0])


@kernel
def entry_fma(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = fma(x[0], x[0], x[0])


@kernel
def entry_printed(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = printed_fam(x[0])


@kernel
def entry_tuple(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    shadowed, other = x[0], 1.0
    out[0] = shadowed + other


@kernel
def entry_comprehension(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    _ = [shadowed for shadowed in range(2)]
    out[0] = shadowed(x[0])
