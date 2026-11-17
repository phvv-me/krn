"""Elementary function folder E1 in krn: floor, one item per element, written to an out-parameter."""

from kbench import setup

import krn
from krn import T, Vector, items, kernel, math


@kernel
def floor(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = math.floor(x[i])


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0],), dtype=T.f32, device=device)
    bench(floor)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
