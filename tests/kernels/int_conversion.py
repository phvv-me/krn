"""Kernels that convert a float constant to an integer inside an operation body: each mask compares against the literal
3221225472, which `int(0.75 * 2**32)` and `int((1 - 0.25) * 2**32)` must equal."""

from krn import Vector, items, kernel
from krn import types as T
from krn._internals.operation import operation


@operation
def below_folded(word: T.u32) -> T.u1:
    return word < int(0.75 * 4294967296.0)


@operation
def below_one_minus(word: T.u32) -> T.u1:
    return word < int((1 - 0.25) * 2**32)


@kernel
def mask_folded(x: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = below_folded(x[i])


@kernel
def mask_one_minus(x: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = below_one_minus(x[i])
