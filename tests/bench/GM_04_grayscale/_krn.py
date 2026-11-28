"""GPU MODE problem 4 in krn: one item per pixel, the three channels read and the luma written to an out-parameter."""

from kbench import setup

import krn
from krn import Matrix, T, Vector, items, kernel


@kernel
def grayscale(rgb: Matrix[T.f32], gray: Vector[T.f32]) -> None:
    for i in items(rgb.shape[0]):
        gray[i] = 0.299 * rgb[i, 0] + 0.587 * rgb[i, 1] + 0.114 * rgb[i, 2]


@setup
def check(data, bench, device):
    (rgb,) = data.inputs
    gray = krn.empty(rgb.shape[0], dtype=T.f32, device=device)
    bench(grayscale)(krn.tensor(rgb, device=device), gray)
    data.check(gray.numpy())
