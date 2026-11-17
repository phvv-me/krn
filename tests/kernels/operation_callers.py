"""Kernels that call the operations of `operation_bodies` from another module by an absolute import: a refusal inside an
expansion, a recursion, and a late registration."""

from krn import Vector, kernel
from krn import types as T
from tests.kernels.operation_bodies import bad_body, loop, scale


@kernel
def entry_bad(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = bad_body(x[0])


@kernel
def entry_loop(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = loop(x[0])


@kernel
def entry_scaled(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = scale(x[0])
