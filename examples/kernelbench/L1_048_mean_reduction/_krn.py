"""KernelBench level 1, problem 48 in krn: the input viewed as a matrix of batch rows by dim1 times dim2 columns, each
output (batch, j) summing its dim1 strided entries in a loop, then the divide by dim1."""

import numpy as np
from kbench import setup

import krn
from krn import Items, Matrix, T, items, kernel


@kernel
def mean_over_dim1(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    count = T.f32(x.shape[1] // y.shape[1])
    for b, j in items(y.shape[0], y.shape[1]):
        total = T.f32(0)
        for i in range(x.shape[1] // y.shape[1]):
            total += x[b, i * y.shape[1] + j]
        y[b, j] = total / count


@setup
def check(data, bench, device):
    (x,) = data.inputs
    flat = np.ascontiguousarray(x.reshape(x.shape[0], -1))
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.f32, device=device)
    bench(mean_over_dim1)(krn.tensor(flat, device=device), y, launch=Items(x.shape[0]))
    data.check(y.numpy())
