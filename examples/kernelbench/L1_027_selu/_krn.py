"""KernelBench level 1, problem 27 in krn: SELU, one item per element, written to an out-parameter."""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def selu(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r, c in items(x.shape[0], x.shape[1]):
        v = x[r, c]
        lift = 1.6732632423543772 * (math.exp(v) - 1.0)
        y[r, c] = math.where(v > 0.0, 1.0507009873554805 * v, 1.0507009873554805 * lift)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(selu)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
