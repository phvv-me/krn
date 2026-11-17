"""KernelBench level 1, problem 3 in krn: one item per output element, each a serial dot product over K of its own batch
matrix pair. The tiled route per batch matrix is the speed phase; this form is the shortest correct one."""

from kbench import setup

import krn
from krn import T, Tensor, items, kernel


@kernel
def bmm(a: Tensor[T.f32, T.L[3]], b: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    for p, r, c in items(out.shape[0], out.shape[1], out.shape[2]):
        total = T.f32(0)
        for k in range(a.shape[2]):
            total += a[p, r, k] * b[p, k, c]
        out[p, r, c] = total


@setup
def check(data, bench, device):
    a, b = data.inputs
    out = krn.empty((a.shape[0], a.shape[1], b.shape[2]), dtype=T.f32, device=device)
    bench(bmm)(krn.tensor(a, device=device), krn.tensor(b, device=device), out)
    data.check(out.numpy())
