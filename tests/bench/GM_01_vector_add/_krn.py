"""GPU MODE problem 1 in krn: one item per element, written to an out-parameter."""

from kbench import setup

import krn
from krn import T, Vector, items, kernel


@kernel
def vector_add(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] + b[i]


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty(a.shape[0], dtype=T.f32, device=device)
    bench(vector_add)(a, b, out)
    data.check(out.numpy())
