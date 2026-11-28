"""GPU MODE problem 7 in krn: one item per element, written to its transposed position."""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel


@kernel
def transpose(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r, c in items(x.shape[0], x.shape[1]):
        out[c, r] = x[r, c]


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.empty((x.shape[1], x.shape[0]), dtype=T.f32, device=device)
    bench(transpose)(krn.tensor(x, device=device), out)
    data.check(out.numpy())
