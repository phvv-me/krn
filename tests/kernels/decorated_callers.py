"""Kernels that call a decorated helper: one of the helper's own module, and one that imports it."""

from krn import Vector, items, kernel
from krn import types as T
from tests.kernels.decorated_helper import doubled as imported_doubled
from tests.kernels.decorated_helper import negated


@negated
def doubled_here(x: float) -> float:
    return x * 2.0


@kernel
def entry_same_module(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = doubled_here(x[i])


@kernel
def entry_imported(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = imported_doubled(x[i])
