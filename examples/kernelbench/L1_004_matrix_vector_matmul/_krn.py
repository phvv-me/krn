"""KernelBench level 1, problem 4 in krn: one item per row of A, each a serial dot product of its row with the vector.
The result is one column of M entries, as the problem's (M, 1) output."""

from kbench import setup

import krn
from krn import Items, Matrix, T, Vector, items, kernel


@kernel
def matvec(a: Matrix[T.f32], x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for r in items(a.shape[0]):
        total = T.f32(0)
        for k in range(a.shape[1]):
            total += a[r, k] * x[k]
        y[r] = total


@setup
def check(data, bench, device):
    a, x = data.inputs
    y = krn.empty(a.shape[0], dtype=T.f32, device=device)
    bench(matvec)(krn.tensor(a, device=device), krn.tensor(x, device=device), y, launch=Items(a.shape[0]))
    data.check(y.numpy().reshape(a.shape[0], 1))
