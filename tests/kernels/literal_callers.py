"""Kernels that call plain helpers with Python float literals: one helper imported from another module, one local."""

from krn import Vector, items, kernel
from krn import types as T
from tests.kernels.literal_helpers import fused_plus


def fused_here(a, b, c):
    return a * b + c + 100.0


@kernel
def entry_imported(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fused_plus(x[i], 2.0, 1.0)


@kernel
def entry_same_module(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fused_here(x[i], 2.0, 1.0)
