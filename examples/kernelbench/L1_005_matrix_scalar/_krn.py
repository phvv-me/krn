"""KernelBench level 1, problem 5 in krn: one item per element, multiplied by the scalar passed as an argument."""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel


@kernel
def matrix_scalar(a: Matrix[T.f32], scale: T.f32, out: Matrix[T.f32]) -> None:
    for r, c in items(a.shape[0], a.shape[1]):
        out[r, c] = a[r, c] * scale


@setup
def check(data, bench, device):
    (a,) = data.inputs
    out = krn.empty((a.shape[0], a.shape[1]), dtype=T.f32, device=device)
    bench(matrix_scalar)(krn.tensor(a, device=device), T.f32(3.14), out)
    data.check(out.numpy())
