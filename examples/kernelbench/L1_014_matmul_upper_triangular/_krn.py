"""KernelBench level 1, problem 14 in krn: one item per output element. Entries below the diagonal are zero, so their
items store zero and skip the dot product; each kept entry is a serial dot product over the full inner dimension of A
and B, since the inputs are not assumed triangular."""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel


@kernel
def triu_matmul(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r, c in items(out.shape[0], out.shape[1]):
        total = T.f32(0)
        if r <= c:
            for k in range(a.shape[1]):
                total += a[r, k] * b[k, c]
        out[r, c] = total


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
    bench(triu_matmul)(a, b, out)
    data.check(out.numpy())
