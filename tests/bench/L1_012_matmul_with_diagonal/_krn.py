"""KernelBench level 1, problem 12 in krn: one item per output element, scaling row r of B by the diagonal entry
A[r]."""

from kbench import setup

import krn
from krn import Matrix, T, Vector, items, kernel


@kernel
def diag_matmul(a: Vector[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r, c in items(out.shape[0], out.shape[1]):
        out[r, c] = a[r] * b[r, c]


@setup
def check(data, bench, device):
    a, b = data.inputs
    out = krn.empty((b.shape[0], b.shape[1]), dtype=T.f32, device=device)
    bench(diag_matmul)(krn.tensor(a, device=device), krn.tensor(b, device=device), out)
    data.check(out.numpy())
