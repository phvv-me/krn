"""GPU MODE problem 3 in krn: one item per code, adding one to its bin with an atomic add."""

from kbench import setup

import krn
from krn import Items, T, Vector, atomic, items, kernel


@kernel
def histogram(codes: Vector[T.f32], bins: Vector[T.u32]) -> None:
    for i in items(codes.shape[0]):
        atomic.add(bins, T.u32(codes[i]), T.u32(1))


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    bins = krn.zeros(256, dtype=T.u32, device=device)
    bench(histogram)(krn.tensor(codes, device=device), bins, launch=Items(codes.size))
    data.check(bins.numpy())
