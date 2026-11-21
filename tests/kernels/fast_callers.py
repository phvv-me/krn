"""Kernels that call one function of `krn.fast.math` on each element, for
tests/integration/test_fast_half_types.py. Each is generic over the float type of its operands."""

from krn import Vector, fast, items, kernel
from krn import types as T


@kernel
def exp_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.math.exp(x[i])


@kernel
def log_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.math.log(x[i])


@kernel
def sqrt_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.math.sqrt(x[i])


@kernel
def sin_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.math.sin(x[i])


@kernel
def cos_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.math.cos(x[i])


EACH = {"exp": exp_each, "log": log_each, "sqrt": sqrt_each, "sin": sin_each, "cos": cos_each}
