"""Kernels that reach the factory closures of `operation_review`, with and without a refusal row, and an exec-defined
operation that a test swaps in for `exec_op`."""

from krn import Vector, kernel
from krn import types as T
from tests.kernels.operation_review import no_op, ok_op


@kernel
def entry_factory_ok(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = ok_op(x[0])


@kernel
def entry_factory_no(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = no_op(x[0])


def exec_op(x: T.f32) -> T.f32:
    """A placeholder that a test replaces with an operation registered from exec text, which has no source."""
    return x


@kernel
def entry_exec(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = exec_op(x[0])
