"""KernelBench level 1, problem 37 in krn: two launches on one stream. The first gives each row of the flattened
tensor its sum of squares and adds it into a one-element total with an atomic add; the second divides every element by
the square root of that total.
"""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, Vector, atomic, items, kernel, math


@kernel
def sum_of_squares(x: Matrix[T.f32], total: Vector[T.f32]) -> None:
    for r in items(x.shape[0]):
        acc = T.f32(0)
        for c in range(x.shape[1]):
            acc = acc + x[r, c] * x[r, c]
        atomic.add(total, 0, acc)


@kernel
def divide_by_norm(x: Matrix[T.f32], total: Vector[T.f32], y: Matrix[T.f32]) -> None:
    norm = math.sqrt(total[0])
    for r, c in items(x.shape[0], x.shape[1]):
        y[r, c] = x[r, c] / norm


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = np.ascontiguousarray(x.reshape(-1, x.shape[3]))
    source = krn.tensor(rows, device=device)
    total = krn.zeros(1, dtype=T.f32, device=device)
    bench(sum_of_squares)(source, total)
    y = krn.empty((rows.shape[0], rows.shape[1]), dtype=T.f32, device=device)
    divide_by_norm(source, total, y)
    data.check(y.numpy().reshape(x.shape))
