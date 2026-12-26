"""The callback family from example 293."""

from kbench import setup

import krn
from krn import Kernel, Matrix, T, Tile, items, kernel, math


@kernel
def soften[E: T.fp](
    x: Matrix[E], y: Matrix[E], by: Kernel[[Tile[T.f32]], Tile[T.f32]], then: Kernel[[Tile[T.f32]], Tile[T.f32]]
) -> None:
    for r in items(x.shape[0]):
        mapped = by(x[r, :].to(T.f32))
        y[r, :] = then(mapped / mapped.sum())


@kernel
def exp_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.exp(v, method="precise")


@kernel
def log_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.log(v, method="precise")


@kernel
def square_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return v * v


@kernel
def root_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.sqrt(v)


@kernel
def same(v: Tile[T.f32]) -> Tile[T.f32]:
    return v


@setup
def check(data, bench, device):
    (values,) = data.inputs
    x = krn.tensor(values, device=device)
    out = krn.empty(values.shape, dtype=x.dtype, device=device)
    by = {"exp": exp_of, "square": square_of}[data.params["by"]]
    then = {"identity": same, "log": log_of, "sqrt": root_of}[data.params["then"]]
    bench(soften)(x, out, by, then)
    data.check(out.numpy())
