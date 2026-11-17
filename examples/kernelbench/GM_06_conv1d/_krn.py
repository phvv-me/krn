"""GPU MODE problem 6 in krn: one item per output, which sums its taps in a loop over the filter."""

from kbench import setup

import krn
from krn import Items, T, Vector, items, kernel


@kernel
def conv1d(x: Vector[T.f32], w: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        acc = T.f32(0)
        for k in range(w.shape[0]):
            acc += x[i + k] * w[k]
        out[i] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    out = krn.empty(x.size - w.size + 1, dtype=T.f32, device=device)
    bench(conv1d)(krn.tensor(x, device=device), krn.tensor(w, device=device), out, launch=Items(out.shape[0]))
    data.check(out.numpy())
